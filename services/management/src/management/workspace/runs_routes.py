"""The routes of a Workspace's Runs and of a project's history: start a Run, finish it, list
them, read one with its records, and every Run of the project (``/history``). Reading needs the
project; starting and finishing need a member who contributes."""

from __future__ import annotations

from contextlib import AsyncExitStack
from dataclasses import dataclass
from hashlib import sha256
from typing import Any, Literal
from uuid import UUID

from fastapi import APIRouter, Depends, Query, Request
from logos_dataset.handoff import PHASES
from logos_dataset.rebuild import table_from_bytes
from logos_dataset.seal import SealError, confirmation_mask, seed_of
from logos_dataset.study import SealSpec
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from management.access.service import (
    ensure_writable_project,
    lock_project_scope,
    require_project_access,
)
from management.core.errors import APIError
from management.core.responses import ApiResponse, ok
from management.core.sessions import Principal, require_active_csrf, require_active_principal
from management.datasets.models import Dataset, DatasetVersion
from management.db.session import get_db
from management.projects.models import ProjectMembership
from management.workspace import final_review, kinds, links, results, runs
from management.workspace import intake as question_intake
from management.workspace.access import workspace_in
from management.workspace.data import lifecycle
from management.workspace.data.lifecycle_routes import open_version
from management.workspace.data.routes import submit_checks
from management.workspace.data.tables import ParentUnreadable, collection_table, parent_table
from management.workspace.execution import initiative
from management.workspace.intake import QuestionIntake
from management.workspace.links_routes import NEXT_STAGE, hand_on
from management.workspace.models import AgentSession, StudyRecord, Workspace
from management.workspace.record import append_record, study_writes
from management.workspace.run_scope import (
    data_floor,
    ensure_runs_it,
    expected_data_floor,
    guard_write,
    requested_run,
)
from management.workspace.session_scope import current_sessions
from management.workspace.turns import ensure_turn_allowed, make_runtime, set_running, turns_of

router = APIRouter(tags=["workspace runs"])


#: The phases a data Workspace's work goes through, in order (``until`` names one).
PHASE_KEYS = tuple(key for key, _ in PHASES)


class RunInput(BaseModel):
    dataset_version_id: UUID = Field(
        description="An intake, published, or Dataset Collection version."
    )
    role: Literal["primary"] = "primary"
    package_sha256: str | None = Field(
        default=None, description="Collection hash from preview; rejects a stale selection."
    )

    model_config = {"extra": "forbid"}


class RunSplit(BaseModel):
    method: Literal["random", "tail_by_order", "by_time", "by_group"]
    fraction: float = Field(default=0.2, ge=0.05, le=0.5)
    column: str | None = Field(default=None, min_length=1)

    def spec(self) -> SealSpec:
        return self.method, self.fraction, [self.column] if self.column else []


class RunStart(BaseModel):
    """What a Run is started for. ``title`` and ``purpose`` alone open a Run of any Workspace.
    A data Workspace also takes the data it works on and how far the core goes: the researcher
    chooses, the Platform works."""

    title: str = Field(min_length=1, max_length=120)
    purpose: str | None = Field(
        default=None, max_length=2000, description="Why this Run, in the researcher's words."
    )
    inputs: list[RunInput] = Field(
        default_factory=list, max_length=1,
        description="Exactly one explicitly selected dataset version for a Data run.",
    )  # fmt: skip
    aim: Literal["explore", "predict_or_test", "describe", "prepare_for_others"] | None = Field(
        default=None, description="How the data will be used; needed to open the Workspace."
    )
    outcome: str | None = Field(default=None, max_length=200)
    split: RunSplit | None = Field(default=None, description="Omit for a recommendation at Intake.")
    until: str | None = Field(
        default=None,
        description="The phase the work stops after (`intake` … `handoff`): the agent works "
        "the phases up to it, asking the researcher on cards. None: no agent turn.",
    )
    defer_checks: bool = Field(
        default=False, description="Open without checks or an agent turn, allowing sealing first."
    )
    question_intake: QuestionIntake | None = None
    question_link_id: str | None = Field(
        default=None, description="Accepted Data to Question link to use for this Run."
    )
    handoff_link_id: str | None = Field(
        default=None, description="Accepted Design to Execution link this Run carries out."
    )


class GoalDecision(BaseModel):
    seq: int = Field(gt=0)
    action: Literal["update", "stop"]
    purpose: str | None = Field(default=None, max_length=2000)


class RunFinish(BaseModel):
    status: Literal["completed", "failed", "stopped", "abandoned"]
    reason: str | None = Field(default=None, max_length=2000)
    handoff: bool = False
    revision: int | None = Field(default=None, ge=1)
    restatement: str | None = Field(default=None, max_length=4000)
    hand_on: bool = Field(
        default=False,
        description="With a completed Data or Hypothesis Run: the next stage gets it with the "
        "same decision, at once when its publisher is the only Project Manager, else as a request "
        "to the managers. `handed_on` in the answer is that link, or null when it has to be "
        "handed on by hand.",
    )


async def _contributes(
    db: AsyncSession, principal: Principal, project_id: UUID
) -> ProjectMembership | None:
    project, membership = await require_project_access(db, principal, project_id, contribute=True)
    ensure_writable_project(project)
    return membership


@router.get(
    "/{project_id}/workspaces/{workspace_id}/runs",
    response_model=ApiResponse[list[dict[str, Any]]],
    summary="The Runs of a Workspace, the latest first",
)
async def list_runs(
    project_id: UUID,
    workspace_id: UUID,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[list[dict[str, Any]]]:
    await require_project_access(db, principal, project_id)
    workspace = await workspace_in(db, project_id, workspace_id)
    found = await runs.runs_of(db, workspace.id)
    return ok([r.item() for r in reversed(found)])


@router.post(
    "/{project_id}/workspaces/{workspace_id}/runs",
    status_code=201,
    response_model=ApiResponse[dict[str, Any]],
    summary="Start the next Run of a Workspace",
)
async def start_run(
    project_id: UUID,
    workspace_id: UUID,
    body: RunStart,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[dict[str, Any]]:
    """Start a Run. Data requires one selected version, preflighted before creating the Run.
    Checks and an optional agent turn start unless ``defer_checks`` is true. A failure after
    opening ends the Run as failed. ``work`` describes what was started."""
    app_state = request.app.state
    await _contributes(db, principal, project_id)
    workspace = await workspace_in(db, project_id, workspace_id)
    if body.question_intake is not None and workspace.kind != "question":
        raise APIError(422, "INVALID_INTAKE", "Question intake belongs to a Question Workspace")
    if body.question_link_id is not None and (
        workspace.kind != "question" or body.question_intake is not None
    ):
        raise APIError(422, "INVALID_INTAKE", "Select a link or a new intake for a Question Run")
    if body.question_intake is not None and body.question_intake.mode == "dsw":
        raise APIError(422, "INVALID_INTAKE", "Select an accepted data link for this intake")
    if body.handoff_link_id is not None and workspace.kind != "execution":
        raise APIError(422, "INVALID_HANDOFF", "Only an Execution Run is started on a handoff")
    chosen = await _resolve(app_state, db, project_id, workspace, body)
    if body.until and not body.defer_checks:
        await ensure_turn_allowed(app_state, db, project_id)
    plan = {
        key: value
        for key, value in {
            "until": body.until,
            "aim": body.aim,
            "outcome": body.outcome,
            "split": body.split.model_dump(exclude_none=True) if body.split else None,
            "combination": chosen.report,
            "fresh_data": workspace.kind == "data" and bool(body.inputs),
            "defer_checks": body.defer_checks,
        }.items()
        if value
    }
    await db.commit()
    async with study_writes(app_state, workspace_id) as writes:
        if chosen.primary is not None:
            await lock_project_scope(writes, project_id)
            version = await writes.scalar(
                select(DatasetVersion).where(
                    DatasetVersion.id == chosen.primary.dataset_version_id
                ).with_for_update()
            )
            dataset = await writes.get(Dataset, version.dataset_id) if version else None
            if (version is None or dataset is None or dataset.project_id != project_id
                    or version.layout != chosen.layout
                    or version.package_sha256 != chosen.package_sha256
                    or version.output_sha256 != chosen.output_sha256):
                raise APIError(
                    409, "DATASET_CHANGED", "The selected dataset version changed; preview again"
                )
        held = await writes.scalar(
            select(Workspace).where(Workspace.id == workspace_id).with_for_update()
        )
        intake = (
            await question_intake.snapshot(writes, project_id, body.question_intake)
            if body.question_intake is not None
            else None
        )
        binding = lineage = conditions = None
        if body.question_link_id is not None:
            intake, binding, lineage, conditions = await links.question_run_source(
                writes, held, body.question_link_id
            )
        made = await runs.start_run(
            writes, app_state, held, actor_user_id=principal.user.id, title=body.title,
            purpose=body.purpose, datasets=chosen.described if chosen.primary is not None else None,
            plan=plan or None, question_intake=intake, question_data=binding,
            lineage=lineage, conditions=conditions, handoff_link_id=body.handoff_link_id,
        )  # fmt: skip
    work: dict[str, Any] = {"opened": False, "checks_job_id": None, "session_id": None,
                            "turn_id": None}  # fmt: skip
    session = None
    run_token = requested_run.set((workspace.id, made.id))
    floor_token = expected_data_floor.set(
        (workspace.id, made.start_seq) if workspace.kind == "data" and body.inputs else None
    )
    try:
        if workspace.kind == "data":
            revision, _, _ = await open_version(
                app_state, db, principal, workspace, chosen.primary.dataset_version_id,
                body.aim, body.outcome,
            )  # fmt: skip
            work["opened"] = True
            if not body.defer_checks and not await _checked(db, workspace.id):
                work["checks_job_id"] = await submit_checks(
                    app_state, db, principal, workspace, revision.opened_from_version_id,
                    outcome=body.outcome if body.split else None,
                    split=body.split.spec() if body.split else None,
                )
        if body.until and not body.defer_checks:
            session = await _session_for(
                db, app_state, workspace, principal, fresh=bool(body.inputs)
            )
            runtime = await make_runtime(app_state, workspace, session, principal.user.id)
            session = await set_running(app_state, workspace.id, session.id, waiting=False)
            turns_of(app_state).start(
                app_state, session.id, runtime, workspace.id,
                text=_turn_text(made, body), turn_id=session.turn_id,
            )  # fmt: skip
            work["session_id"], work["turn_id"] = str(session.id), session.turn_id
        handed = any(i.get("object_kind") == "design.handed" for i in made.data["inputs"])
        if workspace.kind == "execution" and handed:
            # the Run goes on by itself: the development runs start
            initiative.go_on(app_state, workspace.id, principal.user.id)
    except BaseException as error:
        if not isinstance(error, APIError) or error.code not in (
            "RUN_MISMATCH", "DATA_RUN_CHANGED"
        ):
            await _fail(app_state, workspace.id, made.id, session, principal, error)
        raise
    finally:
        expected_data_floor.reset(floor_token)
        requested_run.reset(run_token)
    return ok({**made.item(), "work": work}, "Run started")


@router.post(
    "/{project_id}/workspaces/{workspace_id}/runs/preview",
    response_model=ApiResponse[dict[str, Any]],
    summary="What starting a Run with these files would do, written nowhere",
)
async def preview_run(
    project_id: UUID,
    workspace_id: UUID,
    body: RunStart,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[dict[str, Any]]:
    """Validate and measure the selected version without creating a Run."""
    await _contributes(db, principal, project_id)
    workspace = await workspace_in(db, project_id, workspace_id)
    chosen = await _resolve(request.app.state, db, project_id, workspace, body)
    return ok(
        {
            "datasets": chosen.described,
            "combination": chosen.report,
            "split": body.split.model_dump(exclude_none=True) if body.split else None,
            "opens_workspace": chosen.primary is not None,
            "queues_checks": workspace.kind == "data" and not body.defer_checks,
            "starts_agent": bool(body.until) and not body.defer_checks,
        }
    )


@dataclass
class Chosen:
    primary: RunInput | None
    described: list[dict[str, Any]]
    report: dict[str, Any] | None
    layout: str | None = None
    package_sha256: str | None = None
    output_sha256: str | None = None


async def _resolve(
    app_state, db: AsyncSession, project_id: UUID, workspace: Workspace, body: RunStart
) -> Chosen:
    primary = _primary(workspace, body)
    if primary is None:
        return Chosen(None, [], None)
    if body.aim is None:
        raise APIError(422, "AIM_REQUIRED", "Say how the data will be used to open the Workspace")
    entry = await runs.describe_version(db, primary.dataset_version_id, "primary")
    if entry is None or not await _in_project(db, project_id, entry):
        raise APIError(404, "NOT_FOUND", "Dataset version was not found")
    version = await db.get(DatasetVersion, primary.dataset_version_id)
    if version.layout != "package" and version.kind not in lifecycle.OPENABLE:
        raise APIError(
            409, "VERSION_NOT_OPENABLE", "Choose an intake, published version or collection"
        )
    if primary.package_sha256 is not None and (
        version.layout != "package" or primary.package_sha256 != version.package_sha256
    ):
        raise APIError(409, "DATASET_CHANGED", "The collection changed; preview again")
    if version.layout == "package":
        table, report = await collection_table(db, app_state.file_store, version)
    else:
        try:
            table = await parent_table(db, app_state.file_store, version)
        except ParentUnreadable as error:
            raise APIError(409, "PARENT_UNREADABLE", str(error), reason=error.code) from error
        report = {}
    frame = table_from_bytes(table)
    if body.split:
        split = body.split
        if body.aim != "predict_or_test" or body.defer_checks:
            raise APIError(422, "INVALID_SPLIT", "Choose Predict & seal with initial checks.")
        if not body.outcome or body.outcome not in frame.columns:
            raise APIError(422, "INVALID_SPLIT", "Choose a target column from this dataset.")
        column = split.column
        if (split.method in ("by_group", "by_time")) != bool(column):
            raise APIError(422, "INVALID_SPLIT", "Only group and time splits require a column.")
        if column and (column == body.outcome or column not in frame.columns):
            raise APIError(422, "INVALID_SPLIT", "Choose a dataset column other than the target.")
        try:
            confirmation_mask(
                frame, split.method, split.fraction, seed_of(sha256(table).hexdigest()),
                [column] if column else [],
            )
        except SealError as exc:
            raise APIError(422, "INVALID_SPLIT", str(exc)) from exc
    rows = len(frame)
    report = {**report, "rows": rows, "layout": version.layout,
              "package_sha256": version.package_sha256}
    entry.update(layout=version.layout, package_sha256=version.package_sha256, rows=rows)
    return Chosen(primary, [entry], report, version.layout,
                  version.package_sha256, version.output_sha256)


def _primary(workspace: Workspace, body: RunStart) -> RunInput | None:
    if (body.inputs or body.aim or body.until or body.defer_checks or body.split) and workspace.kind != "data":
        raise APIError(422, "NOT_A_DATA_WORKSPACE", "Data options belong to a Data Workspace")
    if body.until is not None and body.until not in PHASE_KEYS:
        raise APIError(422, "UNKNOWN_PHASE", f"A phase is one of: {', '.join(PHASE_KEYS)}")
    if workspace.kind == "data" and len(body.inputs) != 1:
        raise APIError(422, "ONE_PRIMARY", "Choose exactly one dataset version")
    return body.inputs[0] if body.inputs else None


async def _in_project(db: AsyncSession, project_id: UUID, described: dict[str, Any]) -> bool:
    dataset = await db.get(Dataset, UUID(described["dataset_id"]))
    return dataset is not None and dataset.project_id == project_id


async def _checked(db: AsyncSession, workspace_id: UUID) -> bool:
    """Whether checks were queued for the current data line, including legacy lines."""
    rows = await db.scalars(
        select(StudyRecord.payload).where(
            StudyRecord.workspace_id == workspace_id, StudyRecord.kind == "job.queued",
            StudyRecord.seq > await data_floor(db, workspace_id),
        )
    )
    return any((p or {}).get("job") == "checks" for p in rows)


async def _session_for(
    db: AsyncSession, app_state, workspace: Workspace, principal: Principal,
    *, fresh: bool = False,
) -> AgentSession:
    """Reuse an idle current-line session unless this run explicitly starts fresh data."""
    await guard_write(db, workspace.id)
    query = select(AgentSession).where(
        AgentSession.workspace_id == workspace.id, AgentSession.role == "assistant"
    )
    query = await current_sessions(db, workspace.id, query)
    latest = await db.scalar(query.order_by(AgentSession.created_at.desc()).limit(1))
    if not fresh and latest is not None and latest.status == "idle":
        await db.commit()
        return latest
    row = AgentSession(
        workspace_id=workspace.id,
        role="assistant",
        status="idle",
        created_by=principal.user.id,
        run_id=requested_run.get()[1] if requested_run.get() else None,
    )
    db.add(row)
    await db.commit()
    return row


def _turn_text(run: runs.Run, body: RunStart) -> str:
    """What the agent is asked, written by code from the researcher's choice (in English, as
    every exchange with an agent)."""
    text = (
        f'Run #{run.number:03d} "{body.title}" starts. Work from the current phase up to the '
        f'phase "{body.until}", as the Run\'s instructions say.'
    )
    if body.split:
        text += (
            " The researcher already chose the holdout split. Wait for the initial checks to "
            "finish and use the recorded seal. Do not ask for the split again."
        )
    if body.purpose:
        text += f" The researcher's purpose for it: {body.purpose}"
    return text


async def _fail(app_state, workspace_id: UUID, run_id: str, session, principal, error) -> None:
    """A Run that could not start its work ends `failed` with the reason, and its session goes
    back to idle: nothing is left open with no work in it."""
    code = getattr(error, "code", None) or type(error).__name__
    message = getattr(error, "message", None) or ""
    async with study_writes(app_state, workspace_id) as writes:
        if session is not None:
            row = await writes.get(AgentSession, session.id)
            if row is not None and row.status == "running":
                row.status = "idle"
    async with study_writes(app_state, workspace_id) as writes:
        held = await writes.get(Workspace, workspace_id)
        await runs.finish_run(
            writes, held, run_id, status="failed",
            reason=f"{code}: {message}".strip(": ")[:2000], actor_user_id=principal.user.id,
        )  # fmt: skip
    await results.keep_later(app_state, held, run_id, principal.user.id, "failed")


@router.post(
    "/{project_id}/workspaces/{workspace_id}/runs/{run_id}/goal-review",
    response_model=ApiResponse[dict[str, Any]],
)
async def resolve_goal(
    project_id: UUID, workspace_id: UUID, run_id: str, body: GoalDecision, request: Request,
    principal: Principal = Depends(require_active_csrf),
) -> ApiResponse[dict[str, Any]]:
    token = requested_run.set((workspace_id, run_id))
    try:
        async with study_writes(request.app.state, workspace_id) as db:
            membership = await _contributes(db, principal, project_id)
            workspace = await workspace_in(db, project_id, workspace_id)
            await ensure_runs_it(db, workspace, run_id, principal.user.id, membership)
            if workspace.kind != "data":
                raise APIError(409, "RUN_MISMATCH", "Select a data run.")
            run = await runs.run_of(db, workspace_id, run_id)
            await runs.ensure_finishable(db, workspace, run)
            rows = await runs._records_between(db, workspace_id, run_id, run.start_seq, None)
            review = runs.goal_review(rows)
            if not review or review["seq"] != body.seq:
                raise APIError(409, "GOAL_REVIEW_CHANGED", "The goal review has changed. Refresh this run.")
            if body.action == "stop":
                await runs.finish_run(
                    db, workspace, run_id, status="stopped", actor_user_id=principal.user.id,
                    reason="The research goal does not match the selected dataset.",
                )
            else:
                goal = (body.purpose or "").strip()
                if not goal or goal == (run.item()["purpose"] or "").strip():
                    raise APIError(422, "GOAL_REQUIRED", "Enter a revised research goal.")
                await append_record(
                    db, workspace_id, kind="run.goal_updated",
                    payload={"summary": "Research goal updated.", "purpose": goal,
                             "review_seq": body.seq},
                    actor_kind="user", actor_user_id=principal.user.id,
                    object_kind=runs.RUN, object_id=run_id,
                )
        return ok({"action": body.action}, "Research goal updated" if body.action == "update" else "Run stopped")
    finally:
        requested_run.reset(token)


@router.post(
    "/{project_id}/workspaces/{workspace_id}/runs/{run_id}/finish",
    response_model=ApiResponse[dict[str, Any]],
    summary="Finish the open Run",
)
async def finish_run(
    project_id: UUID,
    workspace_id: UUID,
    run_id: str,
    body: RunFinish,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[dict[str, Any]]:
    """Its outputs and metrics are frozen with it. Refused for a finished Run (409
    ``RUN_FINISHED``), while a turn runs or waits (409 ``RUN_BUSY``), and without a reason for a
    Run that does not end completed (422 ``REASON_REQUIRED``). Stopped or abandoned, it ends as
    it stands: its turn is cancelled and a question of the agent nobody answered is taken back."""
    done = await _finished(request, db, principal, project_id, workspace_id, run_id, body)
    workspace = await workspace_in(db, project_id, workspace_id)
    if body.hand_on and body.status == "completed" and workspace.kind in NEXT_STAGE:
        done = {
            **done,
            "handed_on": await hand_on(
                request.app.state, principal, project_id, workspace, run_id,
                body.restatement or "",
            ),
        }  # fmt: skip
    return ok(done, "Run finished")


async def _finished(
    request: Request,
    db: AsyncSession,
    principal: Principal,
    project_id: UUID,
    workspace_id: UUID,
    run_id: str,
    body: RunFinish,
) -> dict[str, Any]:
    token = requested_run.set((workspace_id, run_id))
    try:
        membership = await _contributes(db, principal, project_id)
        workspace = await workspace_in(db, project_id, workspace_id)
        await ensure_runs_it(db, workspace, run_id, principal.user.id, membership)
        # a kind whose review gates its completion hands on once, through the review and handoff
        gated = kinds.kind_of(workspace.kind).review_gates_completion
        if body.handoff or body.revision is not None or (body.status == "completed" and gated):
            try:
                done = await _complete_handoff(request, db, workspace, run_id, body, principal)
            except APIError as error:
                if (refused := kinds.kind_of(workspace.kind).finish_refused) is not None:
                    await refused(request.app.state, workspace_id, principal.user.id, error)
                raise
            await results.keep_later(request.app.state, workspace, run_id, principal.user.id)
            return done
        given_up = body.status in ("stopped", "abandoned") and bool((body.reason or "").strip())
        if given_up:
            working = list(
                await db.scalars(
                    select(AgentSession.id).where(
                        AgentSession.workspace_id == workspace_id,
                        AgentSession.run_id == run_id,
                        AgentSession.status == "running",
                        AgentSession.role != "tutor",
                    )
                )
            )
            await db.commit()  # the turn writes its own end
            for session_id in working:
                await turns_of(request.app.state).cancel(session_id)
        async with study_writes(request.app.state, workspace_id) as writes:
            workspace = await workspace_in(writes, project_id, workspace_id)
            if given_up:
                await runs.put_down_questions(writes, workspace, run_id, principal.user.id)
            done = await runs.finish_run(
                writes, workspace, run_id, status=body.status, reason=body.reason,
                actor_user_id=principal.user.id,
            )  # fmt: skip
            item = done.item()
        await results.keep_later(
            request.app.state, workspace, run_id, principal.user.id, body.status
        )
        return item

    finally:
        requested_run.reset(token)

async def _complete_handoff(request, db, workspace, run_id, body, principal):
    prepare = kinds.kind_of(workspace.kind).prepare_completion
    if prepare is None or body.status != "completed":
        raise APIError(422, "HANDOFF_UNAVAILABLE", "Select a Run that can complete with a handoff")
    app_state = request.app.state

    def replay(run):
        if run.finished is None:
            return False
        data = run.finished.payload["data"]
        return data.get("handoff") and data.get("data_revision") == body.revision

    run = await runs.run_of(db, workspace.id, run_id)
    if replay(run):
        return run.item()
    await runs.ensure_finishable(db, workspace, run)
    prepared = await prepare(
        app_state,
        db,
        workspace,
        principal,
        body.revision,
        body.restatement,
        getattr(request.state, "request_id", None),
    )
    async with AsyncExitStack() as cleanup:
        async with study_writes(app_state, workspace.id) as writes:
            if prepared.dataset_id is not None:
                # Supersession can append records to other Workspaces on this dataset.
                await writes.get(Dataset, prepared.dataset_id, with_for_update=True)
            held = await writes.get(Workspace, workspace.id, with_for_update=True)
            run = await runs.run_of(writes, held.id, run_id)
            if replay(run):
                return run.item()
            await runs.ensure_finishable(writes, held, run)
            if kinds.kind_of(held.kind).review_gates_completion:
                await final_review.require_review(
                    writes, held, run, missing_message=prepared.review_required_message
                )
            await prepared.publish(writes, held, run, cleanup)
            done = await runs.finish_run(
                writes,
                held,
                run_id,
                status="completed",
                reason=body.reason,
                actor_user_id=principal.user.id,
                data_revision=body.revision,
                handoff=True,
            )
            result = done.item()
            allowed = kinds.kind_of(held.kind).hands_to.values()
            if not any(product["kind"] in allowed for product in result["outputs"]["products"]):
                raise APIError(409, "NO_RUN_HANDOFF", "This Run did not create a handoff product")
        cleanup.pop_all()
    if prepared.dataset_id is not None:
        await kinds.data_published(app_state, workspace.project_id, principal.user.id)
    return result


@router.get(
    "/{project_id}/workspaces/{workspace_id}/runs/{run_id}",
    response_model=ApiResponse[dict[str, Any]],
    summary="One Run with its records, page by page",
)
async def read_run(
    project_id: UUID,
    workspace_id: UUID,
    run_id: str,
    after: int = Query(0, ge=0),
    limit: int = Query(runs.PAGE, ge=1, le=runs.PAGE),
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[dict[str, Any]]:
    """The Run (inputs, lineage, environment, outputs, metrics) and its records after ``after``;
    ``next_after`` names where the next page starts, or is None at the end."""
    token = requested_run.set((workspace_id, run_id))
    try:
        await require_project_access(db, principal, project_id)
        workspace = await workspace_in(db, project_id, workspace_id)
        return ok(await runs.detail(db, workspace, run_id, after=after, limit=limit))

    finally:
        requested_run.reset(token)

@router.get(
    "/{project_id}/history",
    response_model=ApiResponse[list[dict[str, Any]]],
    summary="Every Run of every Workspace of the project, the latest first",
)
async def project_history(
    project_id: UUID,
    brief: bool = Query(
        default=False, description="Each Run as `summary`: what it read and made, no metrics."
    ),
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[list[dict[str, Any]]]:
    await require_project_access(db, principal, project_id)
    found = await runs.project_history(db, project_id)
    if brief:
        found = [{**runs.summary(i), "workspace": i["workspace"]} for i in found]
    return ok(found)


@router.get(
    "/{project_id}/modules",
    response_model=ApiResponse[list[dict[str, Any]]],
    summary="The project by module: each module's Workspaces with their Runs",
)
async def project_modules(
    project_id: UUID,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[list[dict[str, Any]]]:
    """Every module (`data`, `question`, `design`, `execution`, in that order), each with its
    Workspaces (research lines): how many Runs, the open one, the five latest as summaries
    (`reads` → `made`)."""
    await require_project_access(db, principal, project_id)
    return ok(await runs.modules(db, project_id))
