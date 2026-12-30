"""The routes of the links between Workspaces (``links``): ask, decide, revise, withdraw,
answer, and read them. Asking, revising, withdrawing and answering need a member who
contributes (revising and withdrawing: the requester); deciding needs the Project Manager."""

from __future__ import annotations

import logging
from typing import Annotated, Any, Literal
from uuid import UUID

from fastapi import APIRouter, Depends, Query, Request
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from management.access.service import (
    ensure_writable_project,
    other_managers,
    require_project_access,
)
from management.core.errors import APIError
from management.core.responses import ApiResponse, ok
from management.core.sessions import Principal, require_active_csrf, require_active_principal
from management.db.session import get_db
from management.identity.models import User, UserStatus
from management.projects.models import ProjectMembership
from management.workspace import kinds, links, runs
from management.workspace.access import workspace_in
from management.workspace.intake import QuestionIntake
from management.workspace.models import StudyRecord, Workspace
from management.workspace.record import append_record, hub_of, study_writes

logger = logging.getLogger(__name__)

router = APIRouter(tags=["workspace links"])

#: what a finished Run is handed on to with its last decision, and the name of that stage
NEXT_STAGE = {"data": ("question", "Hypothesis"), "question": ("design", "Design")}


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
    conditions: list[Annotated[str, Field(max_length=1000)]] = Field(
        default_factory=list,
        max_length=20,
        description="With an approval: what the next stage has to keep to. The requester accepts "
        "them before anything is passed on, so `pass_on` has no effect with them.",
    )
    pass_on: bool = Field(
        default=False,
        description="With an approval: the next stage receives it at once, without the requester "
        "accepting it first. When it cannot (the study changed since), it stays approved and "
        "waits for the requester.",
    )


class LinkRevision(BaseModel):
    message: str | None = Field(default=None, max_length=4000)
    run_id: str | None = Field(default=None, max_length=64)
    items: list[Item] = Field(default_factory=list, max_length=20)
    question_intake: QuestionIntake | None = None


class LinkWithdrawal(BaseModel):
    reason: str | None = Field(default=None, max_length=4000)


class LinkResponse(BaseModel):
    accept: bool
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
    if made["status"] == links.APPROVED:
        # the plan was approved with its lock: Execution receives it with the request
        made = await _pass_on(request.app.state, project_id, made["id"], None) or made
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
        description="`decide`: the submitted requests the caller can approve. "
        "`answer`: my approved requests waiting for me to accept or decline.",
    ),
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[list[dict[str, Any]]]:
    """``can_approve``: the caller is one who can approve the request now; whoever sent it is not
    while the project has another Project Manager."""
    await require_project_access(db, principal, project_id)
    me = str(principal.user.id)
    manager = await _may(db, principal, project_id, manage=True)
    alone = manager and not await other_managers(db, project_id, principal.user.id)
    found = [
        {**x, "can_approve": manager and x["status"] == "submitted"
         and (alone or x.get("requested_by") != me)}
        for x in await links.links_of(db, project_id)
    ]  # fmt: skip
    if for_me == "decide":
        found = [x for x in found if x["can_approve"]]
    elif for_me == "answer":
        found = [x for x in found if x["status"] == "approved" and x.get("requested_by") == me]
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
    conditions = [c.strip() for c in body.conditions if c.strip()]
    if conditions and body.decision != "approve":
        raise APIError(422, "NOT_AN_APPROVAL", "Conditions go with an approval")
    # nobody is bound by conditions they did not accept
    passing_on = body.pass_on and body.decision == "approve" and not conditions
    async with study_writes(request.app.state, source_id) as writes:
        row = await links.decide(
            writes, project_id, link_id, version=body.version, decision=body.decision,
            reason=body.reason, comments=body.comments,
            approved=[i.model_dump() for i in body.approved], conditions=conditions,
            actor_user_id=principal.user.id, tell=not passing_on,
        )  # fmt: skip
        made = links.item(row)
    if passing_on:
        passed = await _pass_on(request.app.state, project_id, link_id, principal.user.id)
        async with study_writes(request.app.state, source_id) as writes:
            now = await links.current(writes, project_id, link_id)
            await links.tell_decided(writes, project_id, now, passed_on=passed is not None)
        made = passed or made
    return ok(made, "Link decided")


async def _stage(db, project_id: UUID, kind: str, name: str, user_id: UUID) -> Workspace:
    """The Workspace that is the stage ``kind`` of the project: its first one, made when it has
    none yet."""
    found = await db.scalar(
        select(Workspace)
        .where(
            Workspace.project_id == project_id,
            Workspace.kind == kind,
            Workspace.name.not_ilike("[dsw-run:%"),
        )
        .order_by(Workspace.created_at, Workspace.id)
        .limit(1)
    )
    if found is not None:
        return found
    made = Workspace(project_id=project_id, kind=kind, name=name, created_by=user_id)
    db.add(made)
    await db.flush()
    await append_record(
        db, made.id, kind="workspace.created",
        payload={"summary": f"Created Workspace {name} ({kind})."},
        actor_kind="user", actor_user_id=user_id,
    )  # fmt: skip
    return made


async def hand_on(
    app_state, principal: Principal, project_id: UUID, workspace: Workspace, run_id: str, note: str
) -> dict[str, Any] | None:
    """Hand a completed Run on to the next stage with the decision that completed it, so nobody
    asks twice: at once when who published it is the only Project Manager, else as a request to
    the managers. None when it cannot be; the Run stays completed and is handed on by hand."""
    kind, name = NEXT_STAGE[workspace.kind]
    try:
        async with study_writes(app_state, workspace.id) as writes:
            source = await writes.get(Workspace, workspace.id)
            for link in await links.links_of(writes, project_id):
                if link["source"]["run_id"] == run_id and link["target"]["kind"] == kind:
                    return link  # handed on already; the last request is the first of the list
            run = await runs.run_of(writes, source.id, run_id)
            # who published it asks, also when another member's page completes the Run
            asks = await _publisher(writes, source, run) or principal.user.id
            alone = (
                asks == principal.user.id
                and await _may(writes, principal, project_id, manage=True)
                and not await other_managers(writes, project_id, asks)
            )
            title = run.data.get("title") or f"Run #{run.number:03d}"
            row = await links.request_link(
                writes, source, await _stage(writes, project_id, kind, name, asks),
                run_id=run_id, items=None,
                message=note.strip() or f"“{title}” is finished and ready for {name}.",
                question_intake=QuestionIntake(
                    mode="dsw", documents=[], public_sources="propose_first"
                ) if workspace.kind == "data" else None,
                actor_user_id=asks,
            )  # fmt: skip
            if alone:
                row = await links.decide(
                    writes, project_id, str(row.object_id), version=row.version,
                    decision="approve", reason=None, comments=None, approved=None, conditions=[],
                    actor_user_id=asks, tell=False,
                )  # fmt: skip
            made = links.item(row)
    except APIError as error:
        logger.info("a finished run was not handed on: %s", error.code)
        return None
    return (await _pass_on(app_state, project_id, made["id"], None) or made) if alone else made


async def _publisher(db, source: Workspace, run) -> UUID | None:
    carried = kinds.kind_of(source.kind).hands_to[NEXT_STAGE[source.kind][0]]
    rows = await db.execute(
        select(StudyRecord.seq, StudyRecord.actor_user_id)
        .where(
            StudyRecord.workspace_id == source.id,
            StudyRecord.object_kind == carried,
            StudyRecord.kind == "object.committed",
        )
        .order_by(StudyRecord.seq.desc())
        .execution_options(include_all_runs=True)
    )
    return next((user for seq, user in rows if run.holds(seq)), None)


async def _pass_on(app_state, project_id: UUID, link_id: str, manager: UUID | None) -> dict | None:
    """Accept the approved link for its requester, by the ``manager`` who approves it or, with
    none, by their own request; None when it has to wait for them."""
    source_id = await _source_id(app_state, project_id, link_id)
    target_id = await _target_id(app_state, project_id, link_id)
    try:
        async with (
            hub_of(app_state).lock_of(target_id),
            study_writes(app_state, source_id) as writes,
        ):
            requester = UUID(links.item(await links.current(writes, project_id, link_id))
                             ["requested_by"])  # fmt: skip
            row = await links.respond(
                writes, app_state, project_id, link_id, accept=True, note=None,
                actor_user_id=requester, passed_on_by=manager,
            )  # fmt: skip
            made = links.item(row)
            target = await writes.get(Workspace, target_id)
            stays = await writes.scalar(
                select(ProjectMembership.id)
                .join(User, User.id == ProjectMembership.user_id)
                .where(
                    ProjectMembership.project_id == project_id,
                    ProjectMembership.user_id == requester,
                    ProjectMembership.status == "active",
                    User.status == UserStatus.ACTIVE,
                )
            )
    except APIError:
        return None
    received = kinds.kind_of(target.kind).received
    if received is not None:
        received(app_state, target_id, requester if stays or manager is None else manager)
    return made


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
    """Accepting pins the approved versions in the target, where a researcher starts a Run from
    them. Who asked accepts; they, or a manager, decline."""
    await _member(db, principal, project_id)
    source_id = await _source_id(request.app.state, project_id, link_id)
    target_id = await _target_id(request.app.state, project_id, link_id)
    # accepting writes in the target too: its lock is held, as a turn there holds it
    async with (
        hub_of(request.app.state).lock_of(target_id),
        study_writes(request.app.state, source_id) as writes,
    ):
        row = await links.respond(
            writes, request.app.state, project_id, link_id, accept=body.accept, note=body.note,
            actor_user_id=principal.user.id,
            manager=await _may(writes, principal, project_id, manage=True),
        )  # fmt: skip
        made = links.item(row)
        target = await writes.get(Workspace, target_id)
    received = kinds.kind_of(target.kind).received
    if (
        body.accept
        and received is not None
        and (target.kind == "execution" or body.start_assistant)
    ):
        received(request.app.state, target_id, principal.user.id)
    return ok(made, "Link answered")
