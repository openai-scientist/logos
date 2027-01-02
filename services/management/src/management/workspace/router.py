"""Workspaces of a Study: their inputs, agent sessions and turns, requests, the link graph, and
one live event stream each."""

import asyncio
import json
from datetime import date
from typing import Any, Literal
from uuid import UUID

from agents import RunState
from fastapi import APIRouter, Depends, Query, Request
from fastapi.responses import StreamingResponse
from logos_agent import Role, response_of
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from management.access.service import ensure_writable_project, require_project_access
from management.core.errors import APIError
from management.core.responses import ApiResponse, ok
from management.core.sessions import (
    Principal,
    get_principal_without_touch,
    require_active_csrf,
    require_active_principal,
    require_origin,
)
from management.datasets import personal_columns
from management.db.session import get_db
from management.workspace import (
    ask,
    assignment,
    continuity,
    every_kind,  # noqa: F401 - the application is where the kinds are put together
    exposure,
    objects,
    skill_context,
    tutor,
)
from management.workspace.access import workspace_in, writable
from management.workspace.configuration import agent_model
from management.workspace.configuration_routes import router as configuration_router
from management.workspace.data.agent import check_deferred, close_declined
from management.workspace.data.lifecycle_routes import router as lifecycle_router
from management.workspace.data.routes import router as data_router
from management.workspace.data.threads_routes import router as threads_router
from management.workspace.design.routes import router as design_router
from management.workspace.execution.routes import router as execution_router
from management.workspace.explore.routes import router as explore_router
from management.workspace.exposure import versions_now
from management.workspace.kinds import Kind
from management.workspace.links_routes import router as links_router
from management.workspace.models import (
    AgentSession,
    StudyRecord,
    Workspace,
    WorkspaceInput,
)
from management.workspace.phases_routes import results_router
from management.workspace.phases_routes import router as phases_router
from management.workspace.question.routes import router as question_router
from management.workspace.question.survey import surveys_of
from management.workspace.record import (
    append_record,
    hub_of,
    record_item,
    records_after,
    study_reads,
    study_writes,
)
from management.workspace.report_feedback import router as report_feedback_router
from management.workspace.request_scope import bind_workspace_run
from management.workspace.research_routes import router as research_router
from management.workspace.review import background_of
from management.workspace.run_scope import selected_run_id
from management.workspace.runs import run_of
from management.workspace.runs_routes import router as runs_router
from management.workspace.screen import Ask
from management.workspace.session_scope import current_sessions, session_is_current
from management.workspace.turns import (
    ensure_turn_allowed,
    make_runtime,
    require_active_run,
    set_running,
    turns_of,
)
from management.workspace.writing.routes import router as writing_router

router = APIRouter(
    prefix="/projects", tags=["workspaces"], dependencies=[Depends(bind_workspace_run)]
)
router.include_router(data_router)
router.include_router(threads_router)
router.include_router(lifecycle_router)
router.include_router(runs_router)
router.include_router(phases_router)
router.include_router(results_router)
router.include_router(research_router)
router.include_router(report_feedback_router)
router.include_router(links_router)
router.include_router(execution_router)
router.include_router(explore_router)
router.include_router(question_router)
router.include_router(design_router)
router.include_router(writing_router)
router.include_router(configuration_router)

KEEP_ALIVE_SECONDS = 15
STREAM_PAGE = 500


class WorkspaceCreate(BaseModel):
    kind: Kind
    name: str = Field(min_length=1, max_length=200)


class WorkspaceItem(BaseModel):
    id: UUID
    project_id: UUID
    kind: str
    name: str
    last_seq: int
    assignee_user_id: UUID | None = Field(
        default=None, description="The member the Project Manager gave this Workspace to"
    )
    due: date | None = Field(default=None, description="When the member's work is due")


class WorkspaceAssign(BaseModel):
    assignee_user_id: UUID | None = Field(description="The member, or null to take it back")
    due: date | None = None


class ExternalSource(BaseModel):
    source: str = Field(min_length=1, max_length=2000)
    title: str | None = Field(default=None, max_length=200)


class InputPin(BaseModel):
    object_id: str | None = Field(default=None, max_length=64)
    version: int | None = Field(default=None, ge=1)
    external: ExternalSource | None = None


class InputItem(BaseModel):
    id: UUID
    workspace_id: UUID
    object_id: str
    version: int
    source_workspace_id: UUID | None
    external: bool
    stale: bool = False


class SessionCreate(BaseModel):
    role: Role = Role.ASSISTANT


class SessionItem(BaseModel):
    id: UUID
    workspace_id: UUID
    role: str
    status: str
    turn_id: str | None


class TurnCreate(BaseModel):
    text: str = Field(min_length=1, max_length=20000)


class TurnStarted(BaseModel):
    turn_id: str


class Decision(BaseModel):
    call_id: str = Field(min_length=1, max_length=200)
    approve: bool
    # the response to a question of the agent (ask_researcher); it approves the call: choose
    # (``answer`` is the option's label), answer (``answer`` is the researcher's words), clarify
    # (``answer`` is their question back) or defer (later). An ``answer`` alone is a choice when
    # it is an option's label, else the researcher's words.
    response: Literal["choose", "answer", "clarify", "defer"] | None = None
    answer: str | None = Field(default=None, min_length=1, max_length=4000)
    # with approve, on a card of several steps: those the researcher leaves out
    without: list[str] = Field(default_factory=list)
    # with approve, on the card that hands the data on: its columns of personal data as the
    # researcher leaves them, one added or taken off; left out, they agree to those it lists
    personal: list[str] | None = Field(default=None, max_length=500)
    # why the call is not approved, or why steps are left out (``without``), in the researcher's
    # words: the agent reads it and acts on it
    reason: str | None = Field(default=None, min_length=1, max_length=4000)

    def responded(self) -> bool:
        return self.response is not None or self.answer is not None

    def given(self) -> Any:
        if self.response is None:
            return self.answer
        return {"response": self.response, "text": self.answer}


class Decisions(BaseModel):
    decisions: list[Decision] = Field(min_length=1)


class DeferredAnswer(BaseModel):
    """The answer to a question the researcher had left for later, named by its text."""

    question: str = Field(min_length=1, max_length=4000)
    # choose: ``answer`` is one of its options; answer: the researcher's own words
    response: Literal["choose", "answer"]
    answer: str = Field(min_length=1, max_length=4000)


class MessageCreate(BaseModel):
    text: str = Field(min_length=1, max_length=20000)


class MessageQueued(BaseModel):
    turn_id: str
    queued: bool


class Ref(BaseModel):
    kind: str | None = None
    id: str
    version: int | None = None


class RequestCreate(BaseModel):
    target_workspace_id: UUID
    kind: Literal["data_request", "scope_change", "design_deviation"]
    message: str = Field(min_length=1, max_length=4000)
    based_on: list[Ref] = Field(default_factory=list)


class RequestDecision(BaseModel):
    approve: bool


class RecordItem(BaseModel):
    id: str
    seq: int
    study_id: str
    workspace_id: str
    kind: str
    object_id: str | None
    object_kind: str | None
    version: int | None
    status: str | None
    refs: list[dict[str, Any]]
    based_on: list[dict[str, Any]]
    labels: list[str]
    payload: dict[str, Any]
    actor: dict[str, Any]
    created_at: str


class GraphRequest(BaseModel):
    object_id: str
    kind: str
    from_workspace_id: str | None
    to_workspace_id: str
    status: str | None


class Graph(BaseModel):
    workspaces: list[WorkspaceItem]
    inputs: list[InputItem]
    requests: list[GraphRequest]


def workspace_item(row: Workspace, given: dict[str, Any] | None = None) -> WorkspaceItem:
    """``given``: the assignment the Workspace stands under, if any (``assignment.assigned``)."""
    given = given or {}
    return WorkspaceItem(
        id=row.id, project_id=row.project_id, kind=row.kind, name=row.name, last_seq=row.last_seq,
        assignee_user_id=given.get("assignee_user_id"), due=given.get("due"),
    )  # fmt: skip


def session_item(row: AgentSession, status: str | None = None) -> SessionItem:
    return SessionItem(
        id=row.id,
        workspace_id=row.workspace_id,
        role=row.role,
        status=status or row.status,
        turn_id=row.turn_id,
    )


async def _session(
    db: AsyncSession, workspace: Workspace, session_id: UUID, user_id: UUID
) -> AgentSession:
    row = await db.get(AgentSession, session_id)
    if (
        row is None
        or row.workspace_id != workspace.id
        # a design's conversation and a tutor are the researcher's own
        or ((row.design_id is not None or row.role == Role.TUTOR) and row.created_by != user_id)
    ):
        raise APIError(404, "NOT_FOUND", "Session was not found")
    if not await session_is_current(db, workspace.id, row.id):
        raise APIError(404, "NOT_FOUND", "Session was not found")
    return row


def _goes_on(session: AgentSession) -> None:
    """Refuse to go on with a conversation about one plan, from before the Workspace had one
    assistant and one tutor: it is kept to be read."""
    if session.design_id is not None:
        raise APIError(
            409, "USE_WORKSPACE_ASK",
            "This older conversation about one plan can only be read: ask the tutor or the "
            "assistant of the Workspace instead.",
        )  # fmt: skip


async def _input_item(db: AsyncSession, item: WorkspaceInput) -> InputItem:
    """``stale``: the Study Record told the Workspace this input has a newer version
    (``input.stale``)."""
    told = await db.scalars(
        select(StudyRecord.payload).where(
            StudyRecord.workspace_id == item.workspace_id, StudyRecord.kind == "input.stale"
        )
    )
    return InputItem(
        id=item.id,
        workspace_id=item.workspace_id,
        object_id=item.object_id,
        version=item.version,
        source_workspace_id=item.source_workspace_id,
        external=item.external,
        stale=any((p or {}).get("input_id") == str(item.id) for p in told),
    )


@router.post("/{project_id}/workspaces", status_code=201, response_model=ApiResponse[WorkspaceItem])
async def create_workspace(
    project_id: UUID,
    body: WorkspaceCreate,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[WorkspaceItem]:
    await writable(db, principal, project_id)
    async with study_writes(request.app.state) as writes:
        row = Workspace(project_id=project_id, kind=body.kind, name=body.name)
        row.created_by = principal.user.id
        writes.add(row)
        await writes.flush()
        await append_record(
            writes,
            row.id,
            kind="workspace.created",
            payload={"summary": f"Created Workspace {body.name} ({body.kind})."},
            actor_kind="user",
            actor_user_id=principal.user.id,
        )
    return ok(workspace_item(row))


@router.get("/{project_id}/workspaces", response_model=ApiResponse[list[WorkspaceItem]])
async def list_workspaces(
    project_id: UUID,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[list[WorkspaceItem]]:
    await require_project_access(db, principal, project_id)
    rows = await db.scalars(
        select(Workspace)
        .where(Workspace.project_id == project_id)
        .order_by(Workspace.created_at, Workspace.id)
    )
    given = await assignment.assigned(db, project_id)
    return ok([workspace_item(row, given.get(row.id)) for row in rows])


@router.put(
    "/{project_id}/workspaces/{workspace_id}/assignee", response_model=ApiResponse[WorkspaceItem]
)
async def assign_workspace(
    project_id: UUID,
    workspace_id: UUID,
    body: WorkspaceAssign,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[WorkspaceItem]:
    """The Project Manager gives the Workspace, and the dataset it studies, to the member who runs
    it. A new assignment replaces the last one. The member is told."""
    project, _ = await require_project_access(db, principal, project_id, manage=True)
    ensure_writable_project(project)
    row = await workspace_in(db, project_id, workspace_id)
    await db.commit()
    async with study_writes(request.app.state, workspace_id) as writes:
        given = await assignment.assign(
            writes,
            row,
            assignee_user_id=body.assignee_user_id,
            due=body.due,
            actor_user_id=principal.user.id,
        )
    return ok(workspace_item(row, given))


@router.get(
    "/{project_id}/workspaces/{workspace_id}/exposures", response_model=ApiResponse[dict[str, Any]]
)
async def list_exposures(
    project_id: UUID,
    workspace_id: UUID,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[dict[str, Any]]:
    """The ledger of what the Workspace's agents saw: one line per tool result that reached the
    model (its scope, part of the rows, whether it read the outcome, hash and size), never a
    value; with the Workspace's scope now."""
    await require_project_access(db, principal, project_id)
    workspace = await db.get(Workspace, workspace_id)
    if workspace is None or workspace.project_id != project_id:
        raise APIError(404, "NOT_FOUND", "Workspace was not found")
    return ok(
        {"scope": await exposure.scope_of(db, workspace), **await exposure.ledger(db, workspace.id)}
    )


@router.get("/{project_id}/workspaces/graph", response_model=ApiResponse[Graph])
async def read_graph(
    project_id: UUID,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[Graph]:
    """The Workspaces of the Study, the inputs they pinned, and the requests still open."""
    await require_project_access(db, principal, project_id)
    workspaces = list(
        await db.scalars(
            select(Workspace)
            .where(Workspace.project_id == project_id)
            .order_by(Workspace.created_at)
        )
    )
    inputs = []
    for workspace in workspaces:
        for item in await objects.active_inputs(db, workspace.id):
            inputs.append(await _input_item(db, item))
    requests = []
    proposals = await db.scalars(
        select(StudyRecord).where(
            StudyRecord.study_id == project_id,
            StudyRecord.object_kind.in_(objects.REQUEST_KINDS),
            StudyRecord.kind == "object.proposed",
        )
    )
    for row in proposals:
        status = await objects.status_of(db, project_id, row.object_id, row.version)
        if status == "proposed":
            requests.append(
                GraphRequest(
                    object_id=row.object_id,
                    kind=row.object_kind,
                    from_workspace_id=row.payload.get("data", {}).get("from_workspace_id"),
                    to_workspace_id=str(row.workspace_id),
                    status=status,
                )
            )
    return ok(
        Graph(workspaces=[workspace_item(w) for w in workspaces], inputs=inputs, requests=requests)
    )


@router.get(
    "/{project_id}/workspaces/{workspace_id}/sessions",
    response_model=ApiResponse[list[SessionItem]],
)
async def list_sessions(
    project_id: UUID,
    workspace_id: UUID,
    request: Request,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[list[SessionItem]]:
    await require_project_access(db, principal, project_id)
    await workspace_in(db, project_id, workspace_id)
    query = select(AgentSession).where(AgentSession.workspace_id == workspace_id)
    rows = await db.scalars(
        (await current_sessions(db, workspace_id, query)).order_by(AgentSession.created_at)
    )
    # a design's conversation and a tutor are the researcher's own (``_session``)
    return ok(
        [
            session_item(row, turns_of(request.app.state).status_of(row))
            for row in rows
            if (row.design_id is None and row.role != Role.TUTOR)
            or row.created_by == principal.user.id
        ]
    )


@router.post(
    "/{project_id}/workspaces/{workspace_id}/inputs",
    status_code=201,
    response_model=ApiResponse[InputItem],
)
async def pin_input(
    project_id: UUID,
    workspace_id: UUID,
    body: InputPin,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[InputItem]:
    await writable(db, principal, project_id)
    async with study_writes(request.app.state, workspace_id) as writes:
        workspace = await workspace_in(writes, project_id, workspace_id)
        item = await objects.pin_input(
            writes,
            workspace,
            actor_user_id=principal.user.id,
            object_id=body.object_id,
            version=body.version,
            external=None if body.external is None else body.external.model_dump(),
        )
        result = await _input_item(writes, item)
    return ok(result)


@router.delete(
    "/{project_id}/workspaces/{workspace_id}/inputs/{input_id}",
    response_model=ApiResponse[dict],
)
async def unpin_input(
    project_id: UUID,
    workspace_id: UUID,
    input_id: UUID,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[dict]:
    await writable(db, principal, project_id)
    async with study_writes(request.app.state, workspace_id) as writes:
        workspace = await workspace_in(writes, project_id, workspace_id)
        await objects.unpin_input(writes, workspace, input_id, actor_user_id=principal.user.id)
    return ok({"id": str(input_id), "unpinned": True})


@router.get(
    "/{project_id}/workspaces/{workspace_id}/skills",
    response_model=ApiResponse[list[dict[str, Any]]],
)
async def list_skills(
    project_id: UUID,
    workspace_id: UUID,
    request: Request,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[list[dict[str, Any]]]:
    """List the Skills for this Workspace, their pinned versions and offers to upgrade."""
    await require_project_access(db, principal, project_id)
    workspace = await workspace_in(db, project_id, workspace_id)
    await db.commit()
    return ok(await skill_context.list_skills(request.app.state, workspace))


@router.post(
    "/{project_id}/workspaces/{workspace_id}/skills/{name}/upgrade",
    response_model=ApiResponse[dict[str, Any]],
)
async def upgrade_skill(
    project_id: UUID,
    workspace_id: UUID,
    name: str,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[dict[str, Any]]:
    """Accept the offered Skill version for later turns in this Workspace."""
    await writable(db, principal, project_id)
    workspace = await workspace_in(db, project_id, workspace_id)
    await db.commit()
    return ok(
        await skill_context.upgrade_skill(request.app.state, workspace, name, principal.user.id)
    )


@router.post(
    "/{project_id}/workspaces/{workspace_id}/sessions",
    status_code=201,
    response_model=ApiResponse[SessionItem],
)
async def open_session(
    project_id: UUID,
    workspace_id: UUID,
    body: SessionCreate,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[SessionItem]:
    await writable(db, principal, project_id)
    if body.role == Role.TUTOR:
        raise APIError(409, "USE_WORKSPACE_ASK", "Ask the tutor through the Workspace's ask")
    workspace = await workspace_in(db, project_id, workspace_id)
    workspace = await db.get(Workspace, workspace.id, with_for_update=True)
    await require_active_run(db, workspace)
    row = AgentSession(
        workspace_id=workspace.id,
        run_id=await selected_run_id(db, workspace.id),
        role=str(body.role),
        status="idle",
        created_by=principal.user.id,
    )
    db.add(row)
    await db.flush()
    return ok(session_item(row))


@router.get(
    "/{project_id}/workspaces/{workspace_id}/sessions/{session_id}",
    response_model=ApiResponse[SessionItem],
)
async def read_session(
    project_id: UUID,
    workspace_id: UUID,
    session_id: UUID,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[SessionItem]:
    """Read the owner's session status and current turn after reconnecting."""
    await require_project_access(db, principal, project_id)
    workspace = await workspace_in(db, project_id, workspace_id)
    row = await _session(db, workspace, session_id, principal.user.id)
    return ok(session_item(row))


@router.post(
    "/{project_id}/workspaces/{workspace_id}/sessions/{session_id}/turns",
    status_code=202,
    response_model=ApiResponse[TurnStarted],
)
async def send_turn(
    project_id: UUID,
    workspace_id: UUID,
    session_id: UUID,
    body: TurnCreate,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[TurnStarted]:
    """Start a turn in the background; its events come on the Workspace's stream."""
    await writable(db, principal, project_id)
    workspace = await workspace_in(db, project_id, workspace_id)
    await require_active_run(db, workspace)
    session = await _session(db, workspace, session_id, principal.user.id)
    _goes_on(session)
    if session.role == Role.TUTOR:
        raise APIError(409, "USE_WORKSPACE_ASK", "Ask the tutor from the Workspace's ask.")
    await ensure_turn_allowed(request.app.state, db, project_id)
    await agent_model(request.app.state, workspace.id, Role(session.role))
    session = await set_running(
        request.app.state,
        workspace_id,
        session.id,
        waiting=False,
        run_actor=principal.user.id,
        run_title=body.text,
    )
    try:
        runtime = await make_runtime(request.app.state, workspace, session, principal.user.id)
    except BaseException:
        async with study_writes(request.app.state, workspace_id) as writes:
            row = await writes.get(AgentSession, session.id)
            row.status = "idle"
        raise
    turns_of(request.app.state).start(
        request.app.state,
        session.id,
        runtime,
        workspace.id,
        text=body.text,
        turn_id=session.turn_id,
        said=body.text,
    )
    return ok(TurnStarted(turn_id=session.turn_id))


@router.post(
    "/{project_id}/workspaces/{workspace_id}/ask",
    status_code=202,
    response_model=ApiResponse[dict[str, Any]],
)
async def ask_tutor(
    project_id: UUID,
    workspace_id: UUID,
    body: Ask,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[dict[str, Any]]:
    """A question to the researcher's tutor about this Workspace, with what they have on screen:
    the conversation goes on in their own session (its memory kept) beside the agent at work,
    which it does not steer; the answer comes on the Workspace's stream."""
    await writable(db, principal, project_id)
    workspace = await workspace_in(db, project_id, workspace_id)
    if not tutor.offered(workspace.kind):
        raise APIError(409, "NO_TUTOR", "This kind of Workspace has no tutor.")
    await db.commit()
    app_state = request.app.state
    session = await tutor.session_for(app_state, workspace, principal.user.id)
    seen = await tutor.screen_text(app_state, workspace, principal.user.id, body.screen)
    turn_id = await tutor.start(
        app_state,
        workspace,
        session,
        principal.user.id,
        body.text.strip() + seen,
        said=body.text.strip(),
    )
    return ok({"turn_id": turn_id, "session_id": str(session.id)})


async def _check_answers(runtime, state: str, answers: dict[str, Any]) -> None:
    """A response goes only to a waiting question, and is one the question takes."""
    if not answers:
        return
    saved = json.loads(state)
    waiting = {
        item.call_id: item
        for item in (await RunState.from_string(runtime.agent, saved["sdk"])).get_interruptions()
    }
    for call_id, answer in answers.items():
        item = waiting.get(call_id)
        spec = runtime.specs.get(item.name or "") if item is not None else None
        if spec is None or spec.asks is None:
            raise APIError(
                422, "NOT_A_QUESTION", "This question no longer waits for an answer: reload it"
            )
        arguments = json.loads(item.arguments or "{}")
        if response_of(arguments, answer) is None:
            raise APIError(
                422,
                "ANSWER_NOT_OFFERED",
                "This question does not take that answer: choose one of its options or say it in "
                "your own words",
            )


async def _waiting(runtime, state: str, ids: list[str]) -> list[tuple[str, dict[str, Any]]]:
    """The waiting calls of ``ids``: each tool with its arguments."""
    if not ids:
        return []
    try:
        items = (
            await RunState.from_string(runtime.agent, json.loads(state)["sdk"])
        ).get_interruptions()
    except Exception:  # noqa: BLE001 - the turn reads it again, and records that it cannot
        return []
    return [(i.name or "", json.loads(i.arguments or "{}")) for i in items if i.call_id in ids]


@router.post(
    "/{project_id}/workspaces/{workspace_id}/sessions/{session_id}/approvals",
    status_code=202,
    response_model=ApiResponse[TurnStarted],
)
async def decide_approvals(
    project_id: UUID,
    workspace_id: UUID,
    session_id: UUID,
    body: Decisions,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[TurnStarted]:
    """Approve or reject the waiting calls; the turn goes on in the background, once the budget
    allows it: a decision is recorded whatever is left to spend."""
    await writable(db, principal, project_id)
    workspace = await workspace_in(db, project_id, workspace_id)
    session = await _session(db, workspace, session_id, principal.user.id)
    _goes_on(session)
    standing = turns_of(request.app.state).status_of(session)
    if standing != "waiting_approval" or session.run_state is None:
        raise APIError(409, "NOTHING_WAITING", "No call of this session waits for a decision")
    decisions = {
        "approve": [d.call_id for d in body.decisions if d.approve],
        "reject": [d.call_id for d in body.decisions if not d.approve],
        "answers": {d.call_id: d.given() for d in body.decisions if d.responded()},
        "reasons": {d.call_id: d.reason for d in body.decisions if d.reason and not d.approve},
    }
    runtime = await make_runtime(request.app.state, workspace, session, principal.user.id)
    await _check_answers(runtime, session.run_state, decisions["answers"])
    declined = await _waiting(runtime, session.run_state, decisions["reject"])
    left_out = []
    for d in body.decisions:
        if not (d.approve and d.without):
            continue
        steps = {
            step
            for name, given in await _waiting(runtime, session.run_state, [d.call_id])
            if name == "data_decide"
            for step in given.get("approve") or []
        }
        if not set(d.without) < steps:  # nothing they left out may be applied unseen
            raise APIError(
                422, "NOT_ON_THE_CARD", "Leave out steps of this card, and not all: decline it"
            )
        left_out += [("data_decide", {"approve": [step], "said": d.reason}) for step in d.without]
    handed = {
        d.call_id: d.personal
        for d in body.decisions
        if d.approve
        and any(
            name == "data_request_handoff"
            for name, _ in await _waiting(runtime, session.run_state, [d.call_id])
        )
    }
    if any(d.personal is not None and d.call_id not in handed for d in body.decisions):
        raise APIError(422, "NOT_ON_THE_CARD", "Only the card that hands the data on lists them")

    async def classify(writes: AsyncSession) -> None:
        """The answer to the personal columns, on what the card itself listed."""
        for call_id, personal in handed.items():
            card = await writes.scalar(
                select(StudyRecord.payload)
                .where(
                    StudyRecord.workspace_id == workspace_id,
                    StudyRecord.kind == "approval.requested",
                    StudyRecord.payload["call_id"].as_string() == call_id,
                )
                .order_by(StudyRecord.seq.desc())
                .limit(1)
            )
            told = (card or {}).get("preview") or {}
            await personal_columns.answered(
                writes, principal, project_id, await versions_now(writes, workspace_id),
                frozenset(told.get("personal") or []), frozenset(told.get("unread") or []),
                personal,
            )  # fmt: skip

    session = await set_running(
        request.app.state, workspace_id, session.id, waiting=True, also=classify
    )
    try:
        await close_declined(
            request.app.state, workspace_id, principal.user.id, declined + left_out
        )
        try:
            await ensure_turn_allowed(request.app.state, db, project_id)
        except APIError:
            kept = await runtime.decide(session.run_state, **decisions)
            async with study_writes(request.app.state, workspace_id) as writes:
                row = await writes.get(AgentSession, session.id)
                row.run_state, row.status = kept, "waiting_approval"
            continuity.once_allowed(request.app.state, workspace_id, session.id, principal.user.id)
            return ok(TurnStarted(turn_id=session.turn_id or ""))
        turns_of(request.app.state).start(
            request.app.state,
            session.id,
            runtime,
            workspace.id,
            state=session.run_state,
            decisions=decisions,
            turn_id=session.turn_id,
        )
    except BaseException:  # the call still waits: decided again, it runs
        async with study_writes(request.app.state, workspace_id) as writes:
            (await writes.get(AgentSession, session.id)).status = "waiting_approval"
        raise
    return ok(TurnStarted(turn_id=session.turn_id or ""))


@router.post(
    "/{project_id}/workspaces/{workspace_id}/questions/deferred",
    response_model=ApiResponse[dict[str, Any]],
)
async def answer_deferred(
    project_id: UUID,
    workspace_id: UUID,
    body: DeferredAnswer,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[dict[str, Any]]:
    """Answer a question left for later. It starts no turn: the agent reads the answer in the
    next one."""
    await writable(db, principal, project_id)
    workspace = await workspace_in(db, project_id, workspace_id)
    if workspace.kind != "data":
        raise APIError(409, "NO_DEFERRED_QUESTION", "This Workspace leaves no question for later")
    await require_active_run(db, workspace)
    await db.commit()
    app_state = request.app.state
    asked = await ask.deferred_question(app_state, workspace.id, body.question)
    if asked is None:
        raise APIError(
            409, "NO_DEFERRED_QUESTION", "This question no longer waits for an answer: reload it"
        )
    given = response_of(asked, {"response": body.response, "text": body.answer})
    if given is None:
        raise APIError(
            422,
            "ANSWER_NOT_OFFERED",
            "This question does not take that answer: choose one of its options or say it in "
            "your own words",
        )
    question = str(asked.get("question") or body.question)
    await ask.answer_deferred(
        app_state, workspace.id, principal.user.id, question, given["response"], given["text"]
    )
    check = None
    if asked.get("kind") == "fact":
        check = await check_deferred(app_state, workspace, principal.user.id, asked, given["text"])
    return ok({"question": question, "answer": given["text"], "check": check})


@router.post(
    "/{project_id}/workspaces/{workspace_id}/sessions/{session_id}/messages",
    status_code=202,
    response_model=ApiResponse[MessageQueued],
)
async def send_message(
    project_id: UUID,
    workspace_id: UUID,
    session_id: UUID,
    body: MessageCreate,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[MessageQueued]:
    """A message while the agent works or waits for a decision: it reaches the model right before
    its next call (``user.message.delivered``). To an idle session, send a turn instead."""
    await writable(db, principal, project_id)
    workspace = await workspace_in(db, project_id, workspace_id)
    session = await _session(db, workspace, session_id, principal.user.id)
    await db.commit()
    async with study_writes(request.app.state, workspace.id) as writes:
        if not turns_of(request.app.state).send(session.id, body.text):
            row = await writes.get(AgentSession, session.id)
            if row.status != "waiting_approval" or row.run_state is None:
                raise APIError(409, "NOT_RUNNING", "No turn of this session runs: send a turn")
            continuity.wait_with(row, [body.text])
        await append_record(
            writes,
            workspace.id,
            kind="user.message.queued",
            payload={
                "summary": "Your message waits for the next model call.",
                "session_id": str(session.id),
                "turn_id": session.turn_id,
                "role": session.role,
                "text": body.text,
            },
            actor_kind="user",
            actor_user_id=principal.user.id,
        )
    return ok(MessageQueued(turn_id=session.turn_id or "", queued=True))


@router.post(
    "/{project_id}/workspaces/{workspace_id}/sessions/{session_id}/cancel",
    response_model=ApiResponse[SessionItem],
)
async def cancel_turn(
    project_id: UUID,
    workspace_id: UUID,
    session_id: UUID,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[SessionItem]:
    """Cancel the running turn, and the review and the literature survey the platform runs beside
    it. A tool already running finishes and its result is dropped; one that waits for that work
    ends with it, so all are stopped together. The answer comes once they have ended."""
    await writable(db, principal, project_id)
    workspace = await workspace_in(db, project_id, workspace_id)
    session = await _session(db, workspace, session_id, principal.user.id)
    await db.commit()
    state = request.app.state
    ends = [turns_of(state).cancel(session.id)]
    if session.role != Role.TUTOR:  # a question to the tutor is no work of the study
        ends += [beside.stop(workspace_id) for beside in (background_of(state), surveys_of(state))]
    if not any(await asyncio.gather(*ends)):
        raise APIError(409, "NOT_RUNNING", "No turn of this session is running")
    await db.refresh(session)
    return ok(session_item(session))


@router.post(
    "/{project_id}/workspaces/{workspace_id}/requests",
    status_code=201,
    response_model=ApiResponse[RecordItem],
)
async def create_request(
    project_id: UUID,
    workspace_id: UUID,
    body: RequestCreate,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[RecordItem]:
    """A request from this Workspace back to another: it appears in the target's stream with
    the target's preview of its impact."""
    await writable(db, principal, project_id)
    async with study_writes(request.app.state, workspace_id) as writes:
        source = await workspace_in(writes, project_id, workspace_id)
        target = await workspace_in(writes, project_id, body.target_workspace_id)
        row = await objects.create_request(
            writes,
            source,
            target,
            kind=body.kind,
            message=body.message,
            based_on=[r.model_dump() for r in body.based_on],
            actor_user_id=principal.user.id,
        )
        item = record_item(row)
    continuity.deliver(request.app.state, body.target_workspace_id)
    return ok(RecordItem(**item))


@router.post(
    "/{project_id}/workspaces/{workspace_id}/requests/{object_id}/decision",
    response_model=ApiResponse[RecordItem],
)
async def decide_request(
    project_id: UUID,
    workspace_id: UUID,
    object_id: str,
    body: RequestDecision,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[RecordItem]:
    """Approve or reject a request that came to this Workspace; a decided one stays decided."""
    await writable(db, principal, project_id)
    async with study_writes(request.app.state, workspace_id) as writes:
        target = await workspace_in(writes, project_id, workspace_id)
        row = await objects.decide_request(
            writes, target, object_id, approve=body.approve, actor_user_id=principal.user.id
        )
        item = record_item(row)
        asker = (
            (await objects.creation(writes, project_id, object_id, 1))
            .payload["data"]
            .get("from_workspace_id")
        )
    # approved: the assistant here is told, when it was not yet; rejected: the one who asked is
    told = workspace_id if body.approve else asker and UUID(asker)
    if told:
        continuity.deliver(request.app.state, told)
    return ok(RecordItem(**item))


@router.get("/{project_id}/workspaces/{workspace_id}/events", summary="SSE stream of a Workspace")
async def stream_events(
    project_id: UUID,
    workspace_id: UUID,
    request: Request,
    after: int | None = Query(default=None, ge=0),
    run_id: str | None = Query(default=None, min_length=1, max_length=64),
) -> StreamingResponse:
    """Study Records of the Workspace or selected run as ``event: record`` with ``id`` = ``seq``,
    from the table first, then each as it commits; the live text of an answer as ``event: delta``
    (no ``id``, never stored). Reconnect with ``Last-Event-ID``; a keep-alive comes every 15 s."""
    if request.headers.get("Origin") is not None:
        require_origin(request)
    start_seq = after or 0
    header = request.headers.get("Last-Event-ID")
    if header is not None:
        try:
            start_seq = max(0, int(header))
        except ValueError:
            pass

    async with study_reads(request.app.state, workspace_id) as db:
        principal = await get_principal_without_touch(request, db)
        await require_project_access(db, principal, project_id)
        await workspace_in(db, project_id, workspace_id)
        if run_id is not None:
            await run_of(db, workspace_id, run_id)
    hub = hub_of(request.app.state)

    async def frames():
        yield "retry: 3000\n\n"
        current = start_seq
        caught_up_sent = False
        async with hub.subscribe(workspace_id) as queue:
            while True:
                try:
                    async with study_reads(request.app.state, workspace_id) as db:
                        # access is checked on every turn: a member removed from the project
                        # receives nothing more from an open stream
                        principal = await get_principal_without_touch(request, db)
                        await require_project_access(db, principal, project_id)
                        page = [
                            (row.seq, json.dumps(record_item(row), ensure_ascii=False))
                            for row in await records_after(
                                db, workspace_id, current, STREAM_PAGE, run_id=run_id
                            )
                        ]
                except APIError as exc:
                    yield f'event: session-ended\ndata: {{"code":"{exc.code}"}}\n\n'
                    return
                for seq, data in page:
                    current = seq
                    yield f"event: record\nid: {seq}\ndata: {data}\n\n"
                if len(page) == STREAM_PAGE:
                    continue
                if not caught_up_sent:
                    caught_up_sent = True
                    yield f'event: caught-up\ndata: {{"seq":{current}}}\n\n'
                while True:
                    try:
                        message = await asyncio.wait_for(queue.get(), KEEP_ALIVE_SECONDS)
                    except TimeoutError:
                        yield ": keep-alive\n\n"
                        break  # read the table again: another process may have written
                    if message[0] == "records":
                        break
                    if run_id is not None and (len(message) < 3 or message[2] != run_id):
                        continue
                    data = json.dumps(message[1], ensure_ascii=False)
                    yield f"event: delta\ndata: {data}\n\n"

    return StreamingResponse(
        frames(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "X-Accel-Buffering": "no",
            "Connection": "keep-alive",
        },
    )
