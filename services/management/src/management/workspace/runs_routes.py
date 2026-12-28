"""The routes of a Workspace's Runs and of a project's history: start a Run, finish it, list
them, read one with its records, and every Run of the project (``/history``). Reading needs the
project; starting and finishing need a member who contributes."""

from __future__ import annotations

from contextlib import AsyncExitStack
from dataclasses import dataclass
from typing import Any, Literal
from uuid import UUID

from fastapi import APIRouter, Depends, Query, Request
from logos_dataset.combine import CombineRefused
from logos_dataset.handoff import PHASES
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from management.access.service import ensure_writable_project, require_project_access
from management.core.errors import APIError
from management.core.responses import ApiResponse, ok
from management.core.sessions import Principal, require_active_csrf, require_active_principal
from management.datasets.models import Dataset, DatasetVersion
from management.db.session import get_db
from management.workspace import closing, final_review, kinds, results, runs
from management.workspace import intake as question_intake
from management.workspace.access import workspace_in
from management.workspace.data import lifecycle
from management.workspace.data.lifecycle_routes import open_version
from management.workspace.data.routes import checked, submit_checks
from management.workspace.data.tables import ParentUnreadable, label_of, measure_line
from management.workspace.intake import QuestionIntake
from management.workspace.models import AgentSession, Workspace
from management.workspace.record import Actor, study_writes
from management.workspace.turns import ensure_turn_allowed, make_runtime, set_running, turns_of

router = APIRouter(tags=["workspace runs"])


#: The phases a data Workspace's work goes through, in order (``until`` names one).
PHASE_KEYS = tuple(key for key, _ in PHASES)


class RunInput(BaseModel):
    dataset_version_id: UUID = Field(description="An `intake` or `published` version.")
    role: Literal["primary", "stack", "lookup"] = Field(
        default="primary",
        description="`primary`: the table the research line studies. `stack`: a file with the "
        "same columns, its rows added under it (a `source_file` column names each row's file). "
        "`lookup`: a table joined to it by `key`, its columns added to every row.",
    )
    key: str | None = Field(
        default=None, max_length=200, description="For a `lookup`: the column both tables share."
    )


class RunStart(BaseModel):
    """What a Run is started for. ``title`` and ``purpose`` alone open a Run of any Workspace.
    A data Workspace also takes the data it works on and how far the core goes: the researcher
    chooses, the Platform works."""

    title: str = Field(min_length=1, max_length=120)
    purpose: str | None = Field(
        default=None, max_length=2000, description="Why this Run, in the researcher's words."
    )
    inputs: list[RunInput] = Field(
        default_factory=list, max_length=20,
        description="The dataset versions it works on: one `primary`, and the files stacked "
        "under it or joined to it. They open a Workspace not yet opened, and are then fixed: a "
        "later Run names the same ones or none.",
    )  # fmt: skip
    aim: Literal["explore", "predict_or_test", "describe", "prepare_for_others"] | None = Field(
        default=None, description="How the data will be used; needed to open the Workspace."
    )
    outcome: str | None = Field(default=None, max_length=200)
    until: str | None = Field(
        default=None,
        description="The phase the work stops after (`intake` … `handoff`): the agent works "
        "the phases up to it, asking the researcher on cards. None: no agent turn.",
    )
    question_intake: QuestionIntake | None = None


class RunFinish(BaseModel):
    status: Literal["completed", "failed", "stopped", "abandoned"]
    reason: str | None = Field(default=None, max_length=2000)
    handoff: bool = False
    revision: int | None = Field(default=None, ge=1)
    restatement: str | None = Field(default=None, max_length=4000)


async def _contributes(db: AsyncSession, principal: Principal, project_id: UUID) -> None:
    project, _ = await require_project_access(db, principal, project_id, contribute=True)
    ensure_writable_project(project)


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
    """Refused (409 ``RUN_OPEN``) while another Run of the Workspace is open. For a data
    Workspace, in this order: the files are checked and their combination measured (422
    ``INPUTS_DO_NOT_COMBINE`` with the rule it breaks, before anything opens); the Run opens
    naming the chosen versions; the Workspace opens on them if it was not opened; the check
    suite is queued if it never ran; with ``until``, the agent starts a turn on the phases up
    to it (it reads the work of each phase the code lists and asks the researcher on cards). If
    a step fails after the Run opened, the Run ends `failed` with the reason. ``work`` in the
    answer: what was started."""
    app_state = request.app.state
    await _contributes(db, principal, project_id)
    workspace = await workspace_in(db, project_id, workspace_id)
    if body.question_intake is not None and workspace.kind != "question":
        raise APIError(422, "INVALID_INTAKE", "Question intake belongs to a Question Workspace")
    chosen = await _resolve(app_state, db, project_id, workspace, body)
    if body.until:
        await ensure_turn_allowed(app_state, db, project_id)
    plan = {
        key: value
        for key, value in {
            "until": body.until,
            "aim": body.aim,
            "outcome": body.outcome,
            "combination": chosen.report,
        }.items()
        if value
    }
    await db.commit()
    async with study_writes(app_state, workspace_id) as writes:
        held = await workspace_in(writes, project_id, workspace_id)
        intake = (
            await question_intake.snapshot(writes, project_id, body.question_intake)
            if body.question_intake is not None
            else None
        )
        made = await runs.start_run(
            writes, app_state, held, actor_user_id=principal.user.id, title=body.title,
            purpose=body.purpose, datasets=chosen.described if chosen.opened is None else None,
            plan=plan or None, question_intake=intake,
        )  # fmt: skip
    work: dict[str, Any] = {"opened": False, "checks_job_id": None, "session_id": None,
                            "turn_id": None}  # fmt: skip
    session = None
    try:
        if workspace.kind == "data" and (chosen.primary is not None or body.until):
            if chosen.opened is None:
                revision, _, _ = await open_version(
                    app_state, db, principal, workspace, chosen.primary.dataset_version_id,
                    body.aim, body.outcome, chosen.specs,
                )  # fmt: skip
                work["opened"] = True
            else:
                revision = chosen.opened
            if not await checked(app_state, db, workspace.id):
                work["checks_job_id"] = await submit_checks(
                    app_state, db, Actor("user", principal.user.id), workspace,
                    revision.opened_from_version_id, by_run=True,
                )  # fmt: skip
        if body.until:
            session = await _session_for(db, app_state, workspace, principal)
            runtime = await make_runtime(app_state, workspace, session, principal.user.id)
            session = await set_running(app_state, workspace.id, session.id, waiting=False)
            turns_of(app_state).start(
                app_state, session.id, runtime, workspace.id,
                text=_turn_text(made, body), turn_id=session.turn_id,
            )  # fmt: skip
            work["session_id"], work["turn_id"] = str(session.id), session.turn_id
    except BaseException as error:
        await _fail(app_state, workspace.id, made.id, session, principal, error)
        raise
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
    """The same checks as starting it, and the measure of the combination: the rows each
    stacked file adds, the rows each lookup finds and misses, the columns it brings and the
    columns of the table the line would study. The researcher reads it before starting."""
    await _contributes(db, principal, project_id)
    workspace = await workspace_in(db, project_id, workspace_id)
    chosen = await _resolve(request.app.state, db, project_id, workspace, body)
    return ok(
        {
            "datasets": chosen.described,
            "combination": chosen.report,
            "opens_workspace": chosen.opened is None and chosen.primary is not None,
            "queues_checks": workspace.kind == "data"
            and (chosen.primary is not None or bool(body.until))
            and not await checked(request.app.state, db, workspace.id),
            "starts_agent": bool(body.until),
        }
    )


@dataclass
class Chosen:
    """The files of a Run, checked: the primary one, the latest revision of a Workspace already
    opened, each version described, the specs its revision keeps and the measured
    combination."""

    primary: RunInput | None
    opened: lifecycle.Revision | None
    described: list[dict[str, Any]]
    specs: list[dict[str, Any]]
    report: dict[str, Any] | None


async def _resolve(
    app_state, db: AsyncSession, project_id: UUID, workspace: Workspace, body: RunStart
) -> Chosen:
    primary = _primary(workspace, body)
    others = [i for i in body.inputs if i.role != "primary"]
    ids = [i.dataset_version_id for i in body.inputs]
    if len(set(ids)) != len(ids):
        raise APIError(422, "INPUT_TWICE", "Each dataset version is chosen once")
    if any(i.role == "lookup" and not (i.key or "").strip() for i in others):
        raise APIError(422, "KEY_REQUIRED", "A lookup names the column both tables share")
    opened = await lifecycle.latest_revision(db, workspace) if workspace.kind == "data" else None
    if opened is None and primary is not None and body.aim is None:
        raise APIError(422, "AIM_REQUIRED", "Say how the data will be used to open the Workspace")
    if opened is None and primary is None and body.until:
        raise APIError(422, "INPUT_REQUIRED", "Choose the data the Workspace opens on")
    if opened is not None and primary is not None:
        if primary.dataset_version_id != opened.opened_from_version_id:
            raise APIError(
                409, "INPUT_NOT_IN_WORKSPACE",
                "This research line studies the version it was opened on; other data is another "
                "Workspace",
            )  # fmt: skip
        declared = sorted((s["version_id"], s["role"], s.get("key")) for s in opened.inputs)
        asked = sorted((str(i.dataset_version_id), i.role, i.key) for i in others)
        if others and asked != declared:
            raise APIError(
                409, "INPUTS_FIXED",
                "The files of a research line are fixed when it opens: the checks, the seal and "
                "the steps read the table they make. Other files are another Workspace",
            )  # fmt: skip
    if opened is not None or primary is None:
        return Chosen(primary, opened, [], [], None)
    described, specs, versions = [], [], {}
    for chosen in [primary, *others]:
        entry = await runs.describe_version(
            db, chosen.dataset_version_id, chosen.role,
            **({"key": chosen.key.strip()} if chosen.key else {}),
        )  # fmt: skip
        if entry is None or not await _in_project(db, project_id, entry):
            raise APIError(404, "NOT_FOUND", "Dataset version was not found")
        if entry["kind"] not in lifecycle.OPENABLE:
            raise APIError(409, "VERSION_NOT_OPENABLE", "Choose an intake or a published version")
        version = await db.get(DatasetVersion, chosen.dataset_version_id)
        versions[chosen.dataset_version_id] = version
        described.append(entry)
        if chosen.role != "primary":
            spec = {
                "version_id": entry["version_id"],
                "dataset_id": entry["dataset_id"],
                "role": chosen.role,
                "label": label_of(await db.get(Dataset, version.dataset_id), version),
                "output_sha256": entry["output_sha256"],
            }
            if chosen.key:
                spec["key"] = chosen.key.strip()
            specs.append(spec)
    report = None
    if specs:
        try:
            report = await measure_line(app_state, db, versions[primary.dataset_version_id], specs)
        except CombineRefused as error:
            raise APIError(422, "INPUTS_DO_NOT_COMBINE", str(error), reason=error.reason) from error
        except ParentUnreadable as error:
            raise APIError(409, "PARENT_UNREADABLE", str(error), reason=error.code) from error
    return Chosen(primary, None, described, specs, report)


def _primary(workspace: Workspace, body: RunStart) -> RunInput | None:
    """The `primary` input, checked: inputs, an aim and phases belong to a data Workspace (the
    others read what a link hands on), and a Run has one table it studies."""
    if (body.inputs or body.aim or body.until) and workspace.kind != "data":
        raise APIError(
            422, "NOT_A_DATA_WORKSPACE",
            "Data, an aim and phases are chosen in a data Workspace; this one reads what an "
            "approved link hands on",
        )  # fmt: skip
    if body.until is not None and body.until not in PHASE_KEYS:
        raise APIError(422, "UNKNOWN_PHASE", f"A phase is one of: {', '.join(PHASE_KEYS)}")
    primaries = [i for i in body.inputs if i.role == "primary"]
    if body.inputs and len(primaries) != 1:
        raise APIError(422, "ONE_PRIMARY", "A Run studies one primary table")
    return primaries[0] if primaries else None


async def _in_project(db: AsyncSession, project_id: UUID, described: dict[str, Any]) -> bool:
    dataset = await db.get(Dataset, UUID(described["dataset_id"]))
    return dataset is not None and dataset.project_id == project_id


async def _session_for(
    db: AsyncSession, app_state, workspace: Workspace, principal: Principal
) -> AgentSession:
    """The Workspace's latest assistant session, when it is idle; else a new one."""
    latest = await db.scalar(
        select(AgentSession)
        .where(AgentSession.workspace_id == workspace.id, AgentSession.role == "assistant")
        .order_by(AgentSession.created_at.desc())
        .limit(1)
    )
    if latest is not None and latest.status == "idle":
        return latest
    row = AgentSession(
        workspace_id=workspace.id,
        role="assistant",
        status="idle",
        created_by=principal.user.id,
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
            app_state, writes, held, run_id, status="failed",
            reason=f"{code}: {message}".strip(": ")[:2000], actor_user_id=principal.user.id,
        )  # fmt: skip
    await results.keep_later(app_state, held, run_id, principal.user.id, "failed")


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
    ``RUN_FINISHED``), while a turn runs, or waits and the Run is to end completed
    (409 ``RUN_BUSY``), and without a reason for a Run that does not end completed (422
    ``REASON_REQUIRED``)."""
    await _contributes(db, principal, project_id)
    workspace = await workspace_in(db, project_id, workspace_id)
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
        return ok(done, "Run finished")
    async with study_writes(request.app.state, workspace_id) as writes:
        workspace = await workspace_in(writes, project_id, workspace_id)
        done = await runs.finish_run(
            request.app.state, writes, workspace, run_id, status=body.status,
            reason=body.reason, actor_user_id=principal.user.id,
        )  # fmt: skip
        item = done.item()
    await results.keep_later(request.app.state, workspace, run_id, principal.user.id, body.status)
    return ok(item, "Run finished")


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
    await runs.ensure_finishable(app_state, db, workspace, run)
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
            await runs.ensure_finishable(app_state, writes, held, run)
            handed = prepared.handed is not None and await prepared.handed(writes, held, run)
            if kinds.kind_of(held.kind).review_gates_completion and not handed:
                await final_review.require_review(
                    writes, held, run, missing_message=prepared.review_required_message
                )
            await prepared.publish(writes, held, run, cleanup)
            done = await runs.finish_run(
                app_state,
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
    await require_project_access(db, principal, project_id)
    workspace = await workspace_in(db, project_id, workspace_id)
    return ok(await runs.detail(db, workspace, run_id, after=after, limit=limit))


@router.get(
    "/{project_id}/workspaces/{workspace_id}/runs/{run_id}/closing",
    response_model=ApiResponse[dict[str, Any]],
    summary="The page the study ends with at this Run",
)
async def read_closing(
    project_id: UUID,
    workspace_id: UUID,
    run_id: str,
    request: Request,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[dict[str, Any]]:
    """The best answer the record holds to the question, with its level, its numbers and their
    source, the person's own words, what was not done and what could change it. With no number it
    says ``not answered yet`` and why. ``kept``: frozen when the Run ended (stopped, failed or
    abandoned); otherwise it is read live, for an open Run too, before the person decides."""
    await require_project_access(db, principal, project_id)
    workspace = await workspace_in(db, project_id, workspace_id)
    run = await runs.run_of(db, workspace_id, run_id)
    state = request.app.state
    found = await results.closing_of(state, db, workspace_id, run_id)
    if found is not None:
        return ok({**found, "kept": True})
    actor = Actor("user", principal.user.id)
    return ok({**await closing.page(state, db, workspace, run, actor, 45), "kept": False})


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
