"""Warn active research runs when their dataset version has been replaced."""

from datetime import UTC, datetime

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from management.datasets.models import DatasetVersion
from management.research.models import ResearchRun, RunEvent, StageRun
from management.notifications.notification_stream import stream_changed

RUNS_KEY = "run_event_stream_runs"

EVENT = "dataset.superseded"


def _warn(db: AsyncSession, run: ResearchRun, stage: StageRun | None, number: int) -> None:
    session = db.sync_session
    pending = any(
        isinstance(row, RunEvent)
        and row.run_id == run.id
        and row.type == EVENT
        and row.payload.get("superseded_by_version") == number
        for row in session.new
    )
    if (
        pending
        or session.scalar(
            select(RunEvent.seq)
            .where(
                RunEvent.run_id == run.id,
                RunEvent.type == EVENT,
                RunEvent.payload["superseded_by_version"].as_integer() == number,
            )
            .limit(1)
        )
        is not None
    ):
        return
    run.last_seq = (run.last_seq or 0) + 1
    session.add(
        RunEvent(
            run_id=run.id,
            stage_run_id=stage.id if stage else None,
            seq=run.last_seq,
            type=EVENT,
            stage_key=stage.stage_key if stage else None,
            step_key=stage.step_key if stage else None,
            iteration=stage.iteration if stage else run.iteration,
            phase=stage.phase if stage else None,
            event_class="platform",
            refs=[],
            created_at=datetime.now(UTC),
            actor="system",
            payload={"dataset_superseded": True, "superseded_by_version": number},
        )
    )
    stream_changed(session, RUNS_KEY, run.id)


async def warn_active_runs(db: AsyncSession, version: DatasetVersion) -> None:
    """Warn active runs when a newly registered version replaces their dataset version."""
    if version.version_number <= 1:
        return
    active_stage = (
        select(StageRun.id)
        .where(
            StageRun.research_run_id == ResearchRun.id,
            StageRun.status.in_(("PENDING", "RUNNING")),
        )
        .exists()
    )
    runs = await db.scalars(
        select(ResearchRun)
        .join(DatasetVersion, ResearchRun.dataset_version_id == DatasetVersion.id)
        .where(
            DatasetVersion.dataset_id == version.dataset_id,
            DatasetVersion.version_number < version.version_number,
            active_stage,
            ResearchRun.status.not_in(("completed", "failed", "stopped")),
        )
        .order_by(ResearchRun.id)
        .with_for_update(of=ResearchRun)
    )
    for run in runs:
        stage = await db.scalar(
            select(StageRun)
            .where(
                StageRun.research_run_id == run.id,
                StageRun.status.in_(("PENDING", "RUNNING")),
            )
            .order_by(StageRun.created_at.desc())
            .limit(1)
        )
        await db.run_sync(lambda session: _warn(db, run, stage, version.version_number))
