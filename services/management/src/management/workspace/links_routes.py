"""The routes of the links between Workspaces (``links``): ask, decide, revise, withdraw,
answer, and read them. Asking, revising, withdrawing and answering need a member who
contributes (revising and withdrawing: the requester); deciding needs the Project Manager."""

from __future__ import annotations

from typing import Any, Literal
from uuid import UUID

from fastapi import APIRouter, Depends, Query, Request
from pydantic import BaseModel, Field
from sqlalchemy.ext.asyncio import AsyncSession

from management.access.service import ensure_writable_project, require_project_access
from management.core.errors import APIError
from management.core.responses import ApiResponse, ok
from management.core.sessions import Principal, require_active_csrf, require_active_principal
from management.db.session import get_db
from management.workspace import continuity, kinds, links, results, runs
from management.workspace.access import workspace_in
from management.workspace.intake import QuestionIntake
from management.workspace.models import Workspace
from management.workspace.record import hub_of, study_reads, study_writes

router = APIRouter(tags=["workspace links"])


class Item(BaseModel):
    object_id: str = Field(min_length=1, max_length=64)
    version: int = Field(ge=1)


class LinkCreate(BaseModel):
    source_workspace_id: UUID
    target_workspace_id: UUID
    run_id: str = Field(min_length=1, max_length=64)
    items: list[Item] = Field(default_factory=list, max_length=20)
    message: str = Field(default="", max_length=4000)
    question_intake: QuestionIntake | None = None


class LinkDecision(BaseModel):
    version: int = Field(ge=1)
    decision: Literal["approve", "request_changes", "reject"]
    reason: str | None = Field(default=None, max_length=4000)
    comments: str | None = Field(default=None, max_length=4000)
    approved: list[Item] = Field(default_factory=list, max_length=20)
    conditions: list[str] = Field(default_factory=list, max_length=20)


class LinkRevision(BaseModel):
    message: str | None = Field(default=None, max_length=4000)
    run_id: str | None = Field(default=None, max_length=64)
    items: list[Item] = Field(default_factory=list, max_length=20)
    question_intake: QuestionIntake | None = None


class LinkWithdrawal(BaseModel):
    reason: str | None = Field(default=None, max_length=4000)


class LinkResponse(BaseModel):
    """``closes_run_id``: the field of the same name of the link as the person read it, none when
    accepting closed nothing."""

    accept: bool
    closes_run_id: str | None = None
    start_assistant: bool = True
    note: str | None = Field(default=None, max_length=4000)


async def _member(db, principal, project_id, *, manage=False) -> None:
    project, _ = await require_project_access(
        db, principal, project_id, manage=manage, contribute=not manage
    )
    ensure_writable_project(project)


async def _source_id(app_state, project_id: UUID, link_id: str) -> UUID:
    """The link's source Workspace, whose lock its steps take (a link never changes Workspace)."""
    async with app_state.session_factory() as db:
        return (await links.current(db, project_id, link_id)).workspace_id


async def _target_id(app_state, project_id: UUID, link_id: str) -> UUID:
    async with app_state.session_factory() as db:
        return links._target_id(await links.current(db, project_id, link_id))


async def _may(db, principal, project_id, **right: bool) -> bool:
    try:
        await require_project_access(db, principal, project_id, **right)
    except APIError:
        return False
    return True


@router.post(
    "/{project_id}/links",
    status_code=201,
    response_model=ApiResponse[dict[str, Any]],
    summary="Ask a Project Manager to link a finished Run to another Workspace",
)
async def request_link(
    project_id: UUID,
    body: LinkCreate,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[dict[str, Any]]:
    await _member(db, principal, project_id)
    await workspace_in(db, project_id, body.source_workspace_id)
    async with study_writes(request.app.state, body.source_workspace_id) as writes:
        source = await workspace_in(writes, project_id, body.source_workspace_id)
        target = await workspace_in(writes, project_id, body.target_workspace_id)
        row = await links.request_link(
            writes, source, target, run_id=body.run_id,
            items=[i.model_dump() for i in body.items], message=body.message,
            question_intake=body.question_intake,
            actor_user_id=principal.user.id,
        )  # fmt: skip
        made = links.item(row)
    return ok(made, "Link requested")


@router.get(
    "/{project_id}/links",
    response_model=ApiResponse[list[dict[str, Any]]],
    summary="The links of the project, the latest first",
)
async def list_links(
    project_id: UUID,
    status: str | None = None,
    for_me: Literal["decide", "answer"] | None = Query(
        default=None,
        description="`decide`: the requests a Project Manager has to decide (submitted). "
        "`answer`: the approved requests that wait for a member who may write in the target "
        "to accept or decline.",
    ),
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[list[dict[str, Any]]]:
    await require_project_access(db, principal, project_id)
    found = await links.links_of(db, project_id)
    if for_me == "decide":
        found = [x for x in found if x["status"] == "submitted"]
        if not await _may(db, principal, project_id, manage=True):
            found = []
    elif for_me == "answer":
        found = [x for x in found if x["status"] == "approved"]
        if not await _may(db, principal, project_id, contribute=True):
            found = []
    return ok([x for x in found if status is None or x["status"] == status])


@router.get(
    "/{project_id}/links/{link_id}",
    response_model=ApiResponse[dict[str, Any]],
    summary="One link with every version of it",
)
async def read_link(
    project_id: UUID,
    link_id: str,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[dict[str, Any]]:
    await require_project_access(db, principal, project_id)
    return ok(await links.history(db, project_id, link_id))


@router.post(
    "/{project_id}/links/{link_id}/decision",
    response_model=ApiResponse[dict[str, Any]],
    summary="The Project Manager's decision on the version they read",
)
async def decide_link(
    project_id: UUID,
    link_id: str,
    body: LinkDecision,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[dict[str, Any]]:
    """409 ``STALE`` when the request moved on since ``version``."""
    await _member(db, principal, project_id, manage=True)
    source_id = await _source_id(request.app.state, project_id, link_id)
    async with study_writes(request.app.state, source_id) as writes:
        row = await links.decide(
            writes, project_id, link_id, version=body.version, decision=body.decision,
            reason=body.reason, comments=body.comments,
            approved=[i.model_dump() for i in body.approved], conditions=body.conditions,
            actor_user_id=principal.user.id,
        )  # fmt: skip
        made = await links.shown(writes, row)
    return ok(made, "Link decided")


@router.post(
    "/{project_id}/links/{link_id}/revise",
    response_model=ApiResponse[dict[str, Any]],
    summary="The requester's revision after a request for changes",
)
async def revise_link(
    project_id: UUID,
    link_id: str,
    body: LinkRevision,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[dict[str, Any]]:
    await _member(db, principal, project_id)
    source_id = await _source_id(request.app.state, project_id, link_id)
    async with study_writes(request.app.state, source_id) as writes:
        row = await links.revise(
            writes, project_id, link_id, message=body.message, run_id=body.run_id,
            items=[i.model_dump() for i in body.items], actor_user_id=principal.user.id,
            question_intake=body.question_intake,
        )  # fmt: skip
        made = links.item(row)
    return ok(made, "Link revised")


@router.post(
    "/{project_id}/links/{link_id}/withdraw",
    response_model=ApiResponse[dict[str, Any]],
    summary="The requester, or a manager with a reason, closes a request not yet answered",
)
async def withdraw_link(
    project_id: UUID,
    link_id: str,
    body: LinkWithdrawal,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[dict[str, Any]]:
    await _member(db, principal, project_id)
    manager = await _may(db, principal, project_id, manage=True)
    source_id = await _source_id(request.app.state, project_id, link_id)
    async with study_writes(request.app.state, source_id) as writes:
        row = await links.withdraw(
            writes, project_id, link_id, reason=body.reason, actor_user_id=principal.user.id,
            manager=manager,
        )  # fmt: skip
        made = links.item(row)
    return ok(made, "Link withdrawn")


@router.post(
    "/{project_id}/links/{link_id}/response",
    response_model=ApiResponse[dict[str, Any]],
    summary="A member accepts an approved link (it runs) or declines it (nothing runs)",
)
async def respond_link(
    project_id: UUID,
    link_id: str,
    body: LinkResponse,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[dict[str, Any]]:
    """Accepting pins the approved versions in the target and starts its next Run; one open there
    ends first, its work stopped and its results kept. Only who asked, or a manager, declines."""
    await _member(db, principal, project_id)
    state = request.app.state
    source_id = await _source_id(state, project_id, link_id)
    target_id = await _target_id(state, project_id, link_id)
    await db.commit()
    # one acceptance at a time in a target: a second one finds what the first left
    async with hub_of(state).lock_of(f"accept:{target_id}"):
        made, kind = await _answer(
            state, principal, project_id, link_id, body, source_id, target_id
        )
    received = kinds.kind_of(kind).received if kind else None
    if received is not None and (kind == "execution" or body.start_assistant):
        received(state, target_id, principal.user.id)
    return ok(made, "Link answered")


async def _answer(
    app_state, principal, project_id, link_id, body: LinkResponse, source_id, target_id
) -> tuple[dict[str, Any], str | None]:
    """The link answered, and the kind of its target when this call accepted it."""
    agreed, stopped = body.closes_run_id, False
    while True:
        try:
            # accepting writes in the target too: its lock is held, as a turn there holds it
            async with (
                hub_of(app_state).lock_of(target_id),
                study_writes(app_state, source_id) as writes,
            ):
                await _member(writes, principal, project_id)  # still one, once the work stopped
                before = await links.current(writes, project_id, link_id)
                row = await links.respond(
                    writes, app_state, project_id, link_id, accept=body.accept, note=body.note,
                    actor_user_id=principal.user.id,
                    manager=await _may(writes, principal, project_id, manage=True),
                    kept=agreed if stopped else None,
                )  # fmt: skip
                accepted = body.accept and row.version != before.version
                target = await writes.get(Workspace, target_id)
                return links.item(row), target.kind if accepted else None
        except links.Replaces as replaces:
            if replaces.run.id != agreed:
                raise APIError(
                    409, "STALE", f"{links.closing(replaces.run, replaces.target)} Read the "
                    "request again and accept if you agree",
                ) from None  # fmt: skip
            number = replaces.run.number
            if not await continuity.halt(app_state, target_id, agreed):
                continue
            async with study_reads(app_state, target_id) as reads:
                old = await reads.get(Workspace, target_id)
            user_id = principal.user.id
            if kinds.kind_of(old.kind).results is not None and not await results.keep(
                app_state, old, agreed, user_id, "stopped"
            ):
                raise APIError(
                    503, "RESULTS_NOT_KEPT", f"The results of Run #{number:03d} could not "
                    "be kept, so it was not replaced. It is still open and its work stopped: "
                    "accept again, or go on in it",
                ) from None  # fmt: skip
            stopped = True
        except APIError as error:
            if not stopped:
                raise
            # what was approved changed while the work stopped: the Run closes, as they agreed
            async with study_writes(app_state, target_id) as writes:
                if (now := await runs.open_run(writes, target_id)) and now.id == agreed:
                    await runs.finish_run(
                        app_state, writes, await writes.get(Workspace, target_id), now.id,
                        status="stopped", actor_user_id=principal.user.id,
                        reason="Stopped for a newer version that could then not be accepted.",
                    )  # fmt: skip
            raise APIError(
                error.status_code, error.code, f"{error.message}. Run #{number:03d} closed "
                "and its results stay: start a new Run to go on",
            ) from error  # fmt: skip
