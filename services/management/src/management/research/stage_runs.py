import logging
from datetime import UTC, datetime

from logos_contract import EVIDENCE_RECORDS
from sqlalchemy import func, select, update

from management.audit.service import record_audit
from management.research import mlflow_mirror
from management.research.models import (
    PiConsultation,
    RunArtifact,
    RunEvent,
    RunGate,
    StageRun,
    TextTranslation,
)
from management.research.project_record import record_stage_end
from management.research.run_event_stream import run_events_changed

logger = logging.getLogger(__name__)


def previous_published_artifact(by_id: dict, stage) -> str | None:
    """The artifact the nearest earlier row of the `prior_stage_run_id` chain published. A rerun
    row's prior is the failed row, which published nothing: walk on to the row that did."""
    seen = {stage.id}
    prior_id = stage.prior_stage_run_id
    while prior_id is not None and prior_id not in seen and (row := by_id.get(prior_id)):
        if artifact_id := (row.config_snapshot or {}).get("published_artifact_id"):
            return artifact_id
        seen.add(prior_id)
        prior_id = row.prior_stage_run_id
    return None


async def has_evidence_records(db, stage_run) -> bool:
    """Whether the stage run published `evidence.records/v1`."""
    return bool(
        await db.scalar(
            select(RunArtifact.id)
            .where(
                RunArtifact.stage_run_id == stage_run.id,
                RunArtifact.schema_id == EVIDENCE_RECORDS,
            )
            .limit(1)
        )
    )


def append_run_event(
    db,
    run,
    stage,
    event_type,
    payload,
    *,
    actor=None,
    source_seq=None,
    envelope=None,
    event_class=None,
    summary=None,
):
    """Add an event to the run's stream. `stage` is None for events before the first stage."""
    run.last_seq = (run.last_seq or 0) + 1
    db.add(
        RunEvent(
            run_id=run.id,
            stage_run_id=stage.id if stage else None,
            seq=run.last_seq,
            source_seq=source_seq,
            type=event_type,
            stage_key=stage.stage_key if stage else None,
            step_key=envelope.step_key if envelope else (stage.step_key if stage else None),
            iteration=stage.iteration if stage else run.iteration,
            phase=envelope.phase if envelope else (stage.phase if stage else None),
            event_class=envelope.event_class if envelope else (event_class or "platform"),
            summary=envelope.summary if envelope else summary,
            refs=list(envelope.refs) if envelope else [],
            created_at=envelope.occurred_at if envelope else datetime.now(UTC),
            actor=actor,
            payload=payload,
        )
    )
    run_events_changed(db, run.id)


async def sync_run_status(db, run, *, stage=None) -> None:
    if stage is None:
        stage = await db.scalar(
            select(StageRun)
            .where(StageRun.research_run_id == run.id)
            .order_by(StageRun.iteration.desc(), StageRun.created_at.desc())
            .limit(1)
        )
    if stage is None:
        return
    try:
        async with db.begin_nested():
            await record_stage_end(db, run, stage)
    except Exception:  # the record is written again by the next backfill; the run goes on
        logger.exception("project record of stage run %s failed", stage.id)
    mlflow_mirror.stage_changed(db, run, stage)
    await mlflow_mirror.stage_finished(db, run, stage)
    before = run.status
    if stage.status in {"FAILED", "STOPPED", "SUPERSEDED"}:
        await db.execute(
            update(RunGate)
            .where(RunGate.stage_run_id == stage.id, RunGate.answer.is_(None))
            .values(answer="closed", answered_at=datetime.now(UTC))
        )
        stage.open_gate = None
        stage.waiting_input = False
    if run.status in {"failed", "stopped", "completed"}:
        return  # a run that ended stays ended; rerun and send-back reopen it before the stage
    if stage.status in {"PENDING", "RUNNING"}:
        if run.status == "budget_exceeded":
            pass  # only a budget top-up moves the run on
        elif stage.phase == "paused":
            run.status = "paused"
        else:
            run.status = "awaiting_review" if stage.open_gate else "running"
    elif stage.status == "COMPLETED":
        run.status = "awaiting_review"
    elif stage.status in {"FAILED", "STOPPED", "ACCEPTED"}:
        run.status = {"FAILED": "failed", "STOPPED": "stopped", "ACCEPTED": "completed"}[
            stage.status
        ]
        if stage.status == "FAILED" and stage.failure:
            run.failure_message = stage.failure.get("message")
    if run.status in {"failed", "stopped", "completed"}:
        run.finished_at = datetime.now(UTC)
        mlflow_mirror.run_changed(db, run)
    if run.status != before and run.status in {"completed", "failed"}:
        # Stage-engine runs end here, not through the Popper status path. Other changes
        # (gates opening, pauses, a stop) are already told by the decision that caused them.
        record_audit(
            db,
            actor_user_id=None,
            action="run.status_changed",
            resource_type="run",
            resource_id=run.id,
            project_id=run.project_id,
            details={"before": before, "after": run.status},
        )


async def recompute_run_tokens(db, run) -> None:
    """The run's tokens are what its stage runs, its PI consultations and the translations of
    what it shows used."""
    await db.flush()
    stages = await db.scalar(
        select(func.coalesce(func.sum(StageRun.tokens_used), 0)).where(
            StageRun.research_run_id == run.id
        )
    )
    consultations = await db.scalar(
        select(func.coalesce(func.sum(PiConsultation.tokens_used), 0)).where(
            PiConsultation.research_run_id == run.id
        )
    )
    translations = await db.scalar(
        select(func.coalesce(func.sum(TextTranslation.tokens_used), 0)).where(
            TextTranslation.run_id == run.id
        )
    )
    run.tokens_used = int(stages) + int(consultations) + int(translations)


def run_over_budget(run) -> bool:
    return run.tokens_used >= run.token_budget


async def pause_running_stage_over_budget(db, run) -> StageRun | None:
    """The run has no tokens left. Marks it `budget_exceeded` and returns the RUNNING stage
    whose engine the caller pauses after commit; a budget top-up continues it."""
    if run.status not in {"running", "awaiting_review"} or not run_over_budget(run):
        return None
    stage = await db.scalar(
        select(StageRun)
        .where(StageRun.research_run_id == run.id, StageRun.status == "RUNNING")
        .order_by(StageRun.created_at.desc())
        .limit(1)
    )
    if stage is None:
        return None
    run.status = "budget_exceeded"
    return stage
