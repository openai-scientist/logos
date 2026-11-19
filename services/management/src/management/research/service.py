"""Run lifecycle: one place decides how a run's status may change and what follows from it."""

from datetime import UTC, datetime
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from management.audit.service import record_audit
from management.authority.service import digest_of
from management.core.errors import APIError
from management.core.roles import ProjectRole
from management.datasets.models import Dataset, DatasetVersion
from management.notifications.service import notify_project_members
from management.projects.models import Project
from management.projects.project_status import refresh_project_status
from management.research.case import load as load_case
from management.research.case import title as case_title
from management.research.models import (
    FINISHED_RUN_STATUSES,
    ResearchContext,
    ResearchRun,
    StageRun,
)
from management.research.schemas.runs import CurrentStage, RunItem


async def get_run(
    db: AsyncSession, project_id: UUID, run_id: UUID, *, lock: bool = False
) -> ResearchRun:
    query = select(ResearchRun).where(
        ResearchRun.id == run_id, ResearchRun.project_id == project_id
    )
    if lock:
        query = query.with_for_update().execution_options(populate_existing=True)
    run = await db.scalar(query)
    if run is None:
        raise APIError(404, "NOT_FOUND", "Run was not found")
    return run


async def apply_run_status(
    db: AsyncSession,
    run: ResearchRun,
    status: str,
    *,
    tokens_used: int | None = None,
    message: str | None = None,
    actor_user_id: UUID | None = None,
    request_id: str | None = None,
) -> bool:
    """Move a run to ``status`` and do what follows. Returns False when nothing changed.

    Reporting the current status again is harmless, so callbacks can be retried.
    A finished run never changes, and the reported tokens only ever go up.
    """
    if tokens_used is not None and tokens_used > run.tokens_used:
        run.tokens_used = tokens_used
    if status == run.status:
        return False
    if run.status in FINISHED_RUN_STATUSES or status == "queued":
        raise APIError(409, "INVALID_RUN_TRANSITION", f"A {run.status} run cannot become {status}")

    now = datetime.now(UTC)
    before = run.status
    run.status = status
    if run.started_at is None and status != "failed":
        run.started_at = now
    if status in FINISHED_RUN_STATUSES:
        run.finished_at = now
        if status != "completed":
            run.failure_message = message

    record_audit(
        db,
        actor_user_id=actor_user_id,
        action="run.status_changed",
        resource_type="run",
        resource_id=run.id,
        project_id=run.project_id,
        request_id=request_id,
        details={"before": before, "after": status},
    )
    if status == "awaiting_review":
        await notify_project_members(
            db,
            run.project_id,
            "run_awaiting_review",
            run_id=run.id,
            roles=(ProjectRole.MANAGER, ProjectRole.RESEARCHER),
        )
    elif status in FINISHED_RUN_STATUSES:
        await notify_project_members(db, run.project_id, "run_finished", run_id=run.id)

    project = await db.get(Project, run.project_id)
    await refresh_project_status(db, project)
    return True


def gate_answer_summary(
    selection: dict | None,
    option_id: str,
    dropped: list[str],
) -> str:
    """The run studio's one-line record of a gate answer; the nouns are the gate's own."""
    one, many = (
        (selection["noun_singular"], selection["noun_plural"]) if selection else ("item", "items")
    )
    if option_id == "reject":
        return f"Asked for new {many}." if selection else "Asked for a new decision."
    parts = []
    if dropped:
        parts.append(f"without {len(dropped)} {one if len(dropped) == 1 else many}")
    target = f" the {many}" if selection else ""
    return f"Approved{target}{' ' + ' and '.join(parts) if parts else ''}."


def _run_query():
    return (
        select(ResearchRun, DatasetVersion, ResearchContext.version_number, Dataset.name)
        .outerjoin(DatasetVersion, DatasetVersion.id == ResearchRun.dataset_version_id)
        .outerjoin(Dataset, Dataset.id == DatasetVersion.dataset_id)
        .outerjoin(ResearchContext, ResearchContext.id == ResearchRun.research_context_id)
    )


def case_version_of(stage: StageRun) -> int | None:
    """The case version a stage run started on, from its snapshot; None before it starts (a
    scheduled or held row keeps the inputs it was created with, not the case it will get)."""
    if stage.engine_run_id is None:
        return None
    params = ((stage.config_snapshot or {}).get("inputs") or {}).get("params") or {}
    version = (params.get("case") or {}).get("version")
    return version if isinstance(version, int) else None


def gate_with_digest(open_gate: dict | None) -> dict | None:
    """The open gate as a client sees it, with the digest its answer is bound to."""
    if open_gate is None:
        return None
    return {**open_gate, "digest": digest_of(open_gate)}


def current_stage_item(stage: StageRun) -> CurrentStage:
    return CurrentStage(
        stage_run_id=str(stage.id),
        stage_key=stage.stage_key,
        engine_key=stage.engine_key,
        status=stage.status,
        phase=stage.phase,
        step_key=stage.step_key,
        waiting_input=bool(stage.waiting_input),
        open_gate=gate_with_digest(stage.open_gate),
        tokens_used=stage.tokens_used,
        case_version=case_version_of(stage),
    )


def _run_item(
    run: ResearchRun,
    version: DatasetVersion | None,
    context_version: int | None,
    dataset_name: str | None,
    stage: StageRun | None = None,
) -> RunItem:
    label = f"RUN-{str(run.id)[:4].upper()}"
    case = load_case(run)
    return RunItem(
        id=str(run.id),
        project_id=str(run.project_id),
        label=label,
        title=case_title(case, dataset_name),
        case=case,
        case_gaps=case.gaps(),
        domains=case.domains,
        review_mode=run.review_mode,
        pipeline_key=run.pipeline_key,
        iteration=run.iteration or 1,
        interaction_mode=run.interaction_mode,
        current_stage=current_stage_item(stage) if stage else None,
        last_seq=run.last_seq or 0,
        last_source_seq=run.last_source_seq or 0,
        dataset_id=str(version.dataset_id) if version else None,
        dataset_version_id=str(version.id) if version else None,
        dataset_version_number=version.version_number if version else None,
        research_context_id=str(run.research_context_id) if run.research_context_id else None,
        research_context_version=context_version,
        created_by_user_id=str(run.created_by_user_id),
        status=run.status,
        auto_review=run.auto_review,
        token_budget=run.token_budget,
        tokens_used=run.tokens_used,
        failure_message=run.failure_message,
        created_at=run.created_at,
        started_at=run.started_at,
        finished_at=run.finished_at,
        updated_at=run.updated_at,
    )


async def _item(db: AsyncSession, run: ResearchRun) -> RunItem:
    await db.flush()
    row = (await db.execute(_run_query().where(ResearchRun.id == run.id))).one()
    stage = await db.scalar(
        select(StageRun)
        .where(StageRun.research_run_id == run.id)
        .order_by(StageRun.iteration.desc(), StageRun.created_at.desc())
        .limit(1)
    )
    return _run_item(run, row[1], row[2], row[3], stage)
