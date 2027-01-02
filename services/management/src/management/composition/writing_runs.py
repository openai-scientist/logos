"""The routes of the paper a Writing Workspace writes with the writing engine
(``workspace.writing.host``): from the package an approved link handed on, or from several
approved studies (``writing_studies``), to a journal's frame when one is chosen."""

from __future__ import annotations

import asyncio
from typing import Any, Literal
from uuid import UUID

from fastapi import APIRouter, Depends, Query, Request, Response
from logos_contract.artifacts.writing_bank import PLATFORM_WRITING_BANK_FRAME
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy.ext.asyncio import AsyncSession

from management.composition import writing_studies
from management.core.errors import APIError
from management.core.responses import ApiResponse, ok
from management.core.sessions import Principal, require_active_csrf, require_active_principal
from management.db.session import get_db
from management.research.writing_bank import frame as frames
from management.workspace.access import open_workspace
from management.workspace.models import Workspace
from management.workspace.record import study_reads
from management.workspace.request_scope import bind_workspace_run
from management.workspace.writing import bridge, host, service, sources

router = APIRouter(
    prefix="/projects/{project_id}/workspaces/{workspace_id}/writing", tags=["workspace writing"],
    dependencies=[Depends(bind_workspace_run)],
)  # fmt: skip


class JournalIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    journal_id: str = Field(min_length=1, max_length=100)
    context_id: str = Field(min_length=1, max_length=100)


class ManuscriptIn(BaseModel):
    """``studies``: the approved studies the paper joins; without it the paper is written from the
    package handed on. ``journal``: the journal it is written for; without it, a general one."""

    model_config = ConfigDict(extra="forbid")
    studies: writing_studies.StudiesIn | None = None
    journal: JournalIn | None = None


class AnswerIn(BaseModel):
    """An answer to the question open now: one of its options, or, where the paper is shown for
    approval, ``approve`` or ``comment`` with what is to change."""

    model_config = ConfigDict(extra="forbid")
    action: Literal["answer", "approve", "comment"]
    option_id: str | None = Field(default=None, max_length=100)
    text: str | None = Field(default=None, max_length=8000)
    params: dict[str, Any] = Field(default_factory=dict)


async def _workspace(
    db: AsyncSession, principal: Principal, project_id: UUID, workspace_id: UUID, *, write: bool
) -> Workspace:
    row = await open_workspace(db, principal, project_id, workspace_id, write=write)
    service.ensure_writing(row)
    await db.commit()
    return row


async def _view(request: Request, workspace: Workspace) -> dict[str, Any] | None:
    async with study_reads(request.app.state, workspace.id) as reads:
        return await host.view(request.app.state, reads, workspace)


async def _handed_on(reads: AsyncSession, workspace: Workspace):
    """(the three documents, the locked plans, where they come from) of the package handed on."""
    package = await service.received(reads, workspace)
    if package is None:
        raise APIError(409, "NO_PACKAGE", "Accept an approved link from Execution first: the "
                       "paper is written from the package it hands on")  # fmt: skip
    found = await sources.package_at(
        reads, workspace.project_id, package["object_id"], package["version"]
    )
    known = await sources.recorded(reads, workspace.project_id, found)
    try:
        documents = await asyncio.to_thread(bridge.build, found["files"], **known)
    except bridge.BridgeRefused as error:
        raise APIError(422, "PACKAGE_NOT_WRITABLE", str(error)) from error
    return documents, bridge.locked_plans(found["files"]), {"package": service.source(package)}


@router.post("/manuscript", status_code=202, response_model=ApiResponse[dict[str, Any]])
async def start_manuscript(
    project_id: UUID,
    workspace_id: UUID,
    request: Request,
    body: ManuscriptIn | None = None,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[dict[str, Any]]:
    """Write a paper: its steps go on by themselves and stop at the questions it asks."""
    workspace = await _workspace(db, principal, project_id, workspace_id, write=True)
    body = body or ManuscriptIn()
    extra = {}
    if body.journal is not None:
        bank = request.app.state.writing_bank
        frame = await frames.capture(bank, db, body.journal.journal_id, body.journal.context_id)
        extra[PLATFORM_WRITING_BANK_FRAME] = frame.model_dump(mode="json", by_alias=True)
        await db.commit()
    async with study_reads(request.app.state, workspace.id) as reads:
        if body.studies is not None:
            documents, plans, source = await writing_studies.documents(
                reads, principal, workspace, body.studies
            )
            source = {**source, "studies": body.studies.model_dump(mode="json")}
            names = ", ".join(x.name for x in body.studies.studies)
            summary = f"Writing one paper from {len(body.studies.studies)} studies: {names}."
        else:
            documents, plans, source = await _handed_on(reads, workspace)
            summary = f"Writing a paper from “{source['package']['title']}”."
    if body.journal is not None:
        source["journal"] = body.journal.model_dump()
    await host.start(
        request.app.state, workspace, principal.user.id, documents=documents, plans=plans,
        source=source, summary=summary, extra=extra,
    )  # fmt: skip
    return ok(await _view(request, workspace))


@router.get("/manuscript", response_model=ApiResponse[dict[str, Any] | None])
async def read_manuscript(
    project_id: UUID,
    workspace_id: UUID,
    request: Request,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[dict[str, Any] | None]:
    """Where the paper stands, the question it waits on, the answers given and its files."""
    workspace = await _workspace(db, principal, project_id, workspace_id, write=False)
    return ok(await _view(request, workspace))


@router.post("/manuscript/questions/{gate_id}", response_model=ApiResponse[dict[str, Any]])
async def answer_manuscript(
    project_id: UUID,
    workspace_id: UUID,
    gate_id: str,
    body: AnswerIn,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[dict[str, Any]]:
    workspace = await _workspace(db, principal, project_id, workspace_id, write=True)
    await host.answer(request.app.state, workspace, principal.user.id, gate_id, body.model_dump())
    return ok(await _view(request, workspace))


@router.post("/manuscript/go-on", status_code=202, response_model=ApiResponse[dict[str, Any]])
async def go_on_with_manuscript(
    project_id: UUID,
    workspace_id: UUID,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[dict[str, Any]]:
    """Go on, from the step it was at, with a paper an outage stopped."""
    workspace = await _workspace(db, principal, project_id, workspace_id, write=True)
    async with study_reads(request.app.state, workspace.id) as reads:
        last = await host.last_of(reads, workspace)
    if last is None:
        raise APIError(404, "NOT_FOUND", "This Workspace has no paper being written")
    await host.go_on(request.app.state, workspace, principal.user.id, last.payload)
    return ok(await _view(request, workspace))


@router.get("/manuscript/events", response_model=ApiResponse[list[dict[str, Any]]])
async def manuscript_events(
    project_id: UUID,
    workspace_id: UUID,
    request: Request,
    after: int = Query(default=0, ge=0),
    limit: int = Query(default=200, ge=1, le=500),
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[list[dict[str, Any]]]:
    """What the writing did, by its own numbering."""
    workspace = await _workspace(db, principal, project_id, workspace_id, write=False)
    return ok(await host.events(request.app.state, workspace, after, limit))


@router.get("/manuscript/files/{file_id}", response_class=Response)
async def manuscript_file(
    project_id: UUID,
    workspace_id: UUID,
    file_id: UUID,
    request: Request,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> Response:
    """One file of the paper."""
    workspace = await _workspace(db, principal, project_id, workspace_id, write=False)
    async with study_reads(request.app.state, workspace.id) as reads:
        found = await host.file_of(reads, workspace, str(file_id))
    store = request.app.state.file_store
    body = b"".join([x async for x in store.open(found["storage_key"])])
    return Response(
        content=body,
        media_type=found["media_type"],
        headers={"Content-Disposition": f'attachment; filename="{found["filename"]}"'},
    )


@router.get("/studies", response_model=ApiResponse[list[dict[str, Any]]])
async def list_studies(
    project_id: UUID,
    workspace_id: UUID,
    request: Request,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[list[dict[str, Any]]]:
    """The approved studies a paper of this Workspace may be written from."""
    workspace = await _workspace(db, principal, project_id, workspace_id, write=False)
    async with study_reads(request.app.state, workspace.id) as reads:
        return ok(await writing_studies.listed(reads, principal, workspace))


@router.post("/studies/check", response_model=ApiResponse[dict[str, Any]])
async def check_studies(
    project_id: UUID,
    workspace_id: UUID,
    request: Request,
    body: writing_studies.ChosenIn,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[dict[str, Any]]:
    """Whether the studies chosen make one paper, what they share, and which approved study of
    the same comparison is not among them. Nothing is started."""
    workspace = await _workspace(db, principal, project_id, workspace_id, write=False)
    async with study_reads(request.app.state, workspace.id) as reads:
        return ok(await writing_studies.checked(reads, principal, workspace, body))


@router.get("/journals", response_model=ApiResponse[dict[str, Any]])
async def list_journals(
    project_id: UUID,
    workspace_id: UUID,
    request: Request,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[dict[str, Any]]:
    """The journals a paper may be written for, as an administrator offers them."""
    await _workspace(db, principal, project_id, workspace_id, write=False)
    return ok(await frames.offered_journals(request.app.state.writing_bank, db))
