"""The routes of a Writing Workspace: the state of the paper, planning it, the outline the person
accepts, a change of one section, and the paper as a file. Reading needs the project; the others
need a member who contributes. A Workspace of another kind answers 409 WRONG_WORKSPACE_KIND."""

from __future__ import annotations

from typing import Any, Literal
from uuid import UUID

from fastapi import APIRouter, Depends, Query, Request, Response
from pydantic import BaseModel, Field
from sqlalchemy.ext.asyncio import AsyncSession

from management.core.responses import ApiResponse, ok
from management.core.sessions import Principal, require_active_csrf, require_active_principal
from management.db.session import get_db
from management.workspace.access import open_workspace
from management.workspace.models import Workspace
from management.workspace.record import study_reads
from management.workspace.writing import engine, exports, host, service

router = APIRouter(
    prefix="/{project_id}/workspaces/{workspace_id}/writing", tags=["workspace writing"]
)


class OutlineIn(BaseModel):
    """``attempt_id``: the outline as the person read it (the field of the same name)."""

    attempt_id: str = Field(min_length=1, max_length=64)
    title: str | None = Field(default=None, max_length=300)
    warrants: dict[str, str] = Field(default_factory=dict)
    sections: dict[str, list[str]] = Field(default_factory=dict)


class FeedbackIn(BaseModel):
    """``version``: the version of the paper the person read."""

    version: int = Field(ge=1)
    section: str = Field(min_length=1, max_length=40)
    text: str = Field(min_length=1, max_length=4000)


async def _workspace(
    db: AsyncSession, principal: Principal, project_id: UUID, workspace_id: UUID, *, write: bool
) -> Workspace:
    row = await open_workspace(db, principal, project_id, workspace_id, write=write)
    service.ensure_writing(row)
    await db.commit()
    return row


async def _view(request: Request, workspace: Workspace) -> dict[str, Any]:
    """The state of the paper, with the ``manuscript`` the writing engine writes when it does."""
    async with study_reads(request.app.state, workspace.id) as db:
        now = await host.view(request.app.state, db, workspace)
        written = now and {"run_id": now["manuscript"], "package": now["source"].get("package"),
                           "studies": now["studies"]}  # fmt: skip
        return {**await service.view(db, workspace), "manuscript": written}


@router.get("", response_model=ApiResponse[dict[str, Any]])
async def read_writing(
    project_id: UUID,
    workspace_id: UUID,
    request: Request,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[dict[str, Any]]:
    """The package handed on, the job running or why the last one stopped, the steps, the outline,
    the review and the paper. ``source_changed``: the outline or the paper rests on a package
    another has replaced here."""
    workspace = await _workspace(db, principal, project_id, workspace_id, write=False)
    return ok(await _view(request, workspace))


@router.post("/start", status_code=202, response_model=ApiResponse[dict[str, Any]])
async def start_writing(
    project_id: UUID,
    workspace_id: UUID,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[dict[str, Any]]:
    """Plan the paper from the package an approved link handed on; the outline then waits."""
    workspace = await _workspace(db, principal, project_id, workspace_id, write=True)
    await engine.start(request.app.state, workspace, principal.user.id)
    return ok(await _view(request, workspace))


@router.post("/outline", status_code=202, response_model=ApiResponse[dict[str, Any]])
async def accept_outline(
    project_id: UUID,
    workspace_id: UUID,
    body: OutlineIn,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[dict[str, Any]]:
    """Accept the outline, with the person's edits; the paper is then written. One accepted whose
    writing stopped is written again as it was accepted."""
    workspace = await _workspace(db, principal, project_id, workspace_id, write=True)
    await engine.accept(request.app.state, workspace, principal.user.id, body.attempt_id,
                        body.model_dump(exclude={"attempt_id"}))  # fmt: skip
    return ok(await _view(request, workspace))


@router.post("/feedback", status_code=202, response_model=ApiResponse[dict[str, Any]])
async def give_feedback(
    project_id: UUID,
    workspace_id: UUID,
    body: FeedbackIn,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[dict[str, Any]]:
    """Revise one section of the version the person read, then check it again: the next version."""
    workspace = await _workspace(db, principal, project_id, workspace_id, write=True)
    await engine.feedback(request.app.state, workspace, principal.user.id, body.version,
                          body.section, body.text)  # fmt: skip
    return ok(await _view(request, workspace))


@router.get("/paper.{fmt}", response_class=Response)
async def download_paper(
    project_id: UUID,
    workspace_id: UUID,
    fmt: Literal["md", "tex", "pdf"],
    request: Request,
    version: int | None = Query(default=None, ge=1),
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> Response:
    """The paper as a file, the latest version or ``version``, with its figures, tables and
    references, and what a reader must know of it. 503 ``PDF_UNAVAILABLE`` where the server cannot
    compile it: the LaTeX source needs no other file."""
    workspace = await _workspace(db, principal, project_id, workspace_id, write=False)
    found = await exports.build(db, workspace, fmt, version)
    return Response(
        content=found.body,
        media_type=found.media_type,
        headers={"Content-Disposition": f'attachment; filename="{found.filename}"'},
    )
