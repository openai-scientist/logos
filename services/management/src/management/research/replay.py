"""Replay of the analysis jobs of a run: queue the stored, sealed request again and compare the
two results. The comparison runs when a replay is read; no stored result is rewritten."""

from typing import Any
from uuid import UUID

from logos_contract import JobResult
from logos_contract.jobs import RowResult
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from management.research.jobs.models import RunnerJob
from management.research.models import StageRun
from management.research.schemas.replay import ReplayItem, ReplayRecord

# Two floats are the same when they differ by at most this share of the larger magnitude (or of 1).
RELATIVE_TOLERANCE = 1e-9
ESTIMATE_FIELDS = ("value", "ci_low", "ci_high", "p_value", "n_used")


def _same(old: Any, new: Any) -> bool:
    if isinstance(old, int | float) and isinstance(new, int | float):
        return abs(old - new) <= RELATIVE_TOLERANCE * max(1.0, abs(old), abs(new))
    return old == new


def _row_differences(old: RowResult, new: RowResult) -> list[str]:
    pairs = [("status", old.status, new.status), ("reason", old.reason, new.reason)]
    for field in ESTIMATE_FIELDS:
        pairs.append(
            (field, getattr(old.estimate, field, None), getattr(new.estimate, field, None))
        )
    return [f"{field}: {a} -> {b}" for field, a, b in pairs if not _same(a, b)]


def compare(source: JobResult, replay: JobResult) -> dict[str, list[str]]:
    """The differences per experiment id; an empty list means every number came back the same."""
    old = {row.experiment_id: row for row in source.rows}
    new = {row.experiment_id: row for row in replay.rows}
    if replay.status == "failed_technical":
        return {key: [f"error: {replay.error}"] for key in old}
    result: dict[str, list[str]] = {}
    for key in sorted(old.keys() | new.keys()):
        if key not in new:
            result[key] = ["row: present -> missing"]
        elif key not in old:
            result[key] = ["row: missing -> present"]
        else:
            result[key] = _row_differences(old[key], new[key])
    if not _same(source.split_mask_sha256, replay.split_mask_sha256):
        mask = f"split_mask_sha256: {source.split_mask_sha256} -> {replay.split_mask_sha256}"
        for differences in result.values():
            differences.append(mask)
    return result


async def replay_sources(db: AsyncSession, run_id: UUID) -> list[RunnerJob]:
    """Per stage run of the run, its latest finished `execute` job that is not itself a replay and
    did not fail technically."""
    jobs = await db.scalars(
        select(RunnerJob)
        .join(StageRun, StageRun.id == RunnerJob.stage_run_id)
        .where(
            StageRun.research_run_id == run_id,
            RunnerJob.kind == "execute",
            RunnerJob.state == "finished",
            RunnerJob.replay_of_job_id.is_(None),
        )
        .order_by(RunnerJob.created_at.desc())
    )
    latest: dict[UUID, RunnerJob] = {}
    for job in jobs:
        if (job.result or {}).get("status") != "failed_technical":
            latest.setdefault(job.stage_run_id, job)
    return list(latest.values())


async def queue_replays(db: AsyncSession, sources: list[RunnerJob]) -> int:
    """Queue one replay per source that has no replay waiting or running; the number queued."""
    waiting = set(
        await db.scalars(
            select(RunnerJob.replay_of_job_id).where(
                RunnerJob.replay_of_job_id.in_([job.id for job in sources]),
                RunnerJob.state.in_(("queued", "running")),
            )
        )
    )
    queued = 0
    for job in sources:
        if job.id in waiting:
            continue
        db.add(
            RunnerJob(
                stage_run_id=job.stage_run_id,
                engine_key=job.engine_key,
                dataset_version_id=job.dataset_version_id,
                kind=job.kind,
                request=job.request,
                replay_of_job_id=job.id,
            )
        )
        queued += 1
    return queued


async def replay_items(db: AsyncSession, run_id: UUID) -> list[ReplayItem]:
    """One item per replay job of the run, newest first."""
    replays = (
        await db.scalars(
            select(RunnerJob)
            .join(StageRun, StageRun.id == RunnerJob.stage_run_id)
            .where(StageRun.research_run_id == run_id, RunnerJob.replay_of_job_id.is_not(None))
            .order_by(RunnerJob.created_at.desc(), RunnerJob.id)
        )
    ).all()
    items = []
    for replay in replays:
        source = await db.get(RunnerJob, replay.replay_of_job_id)
        stage = await db.get(StageRun, replay.stage_run_id)
        prefix = f"{stage.engine_run_id}/"
        source_result = JobResult.model_validate(source.result)
        if replay.result is None:
            records = [
                ReplayRecord(
                    record_id=prefix + row.experiment_id, outcome="pending", differences=[]
                )
                for row in source_result.rows
            ]
        else:
            differences = compare(source_result, JobResult.model_validate(replay.result))
            records = [
                ReplayRecord(
                    record_id=prefix + key,
                    outcome="not_reproduced" if found else "reproduced",
                    differences=found,
                )
                for key, found in differences.items()
            ]
        items.append(
            ReplayItem(
                replay_job_id=replay.id,
                source_job_id=source.id,
                stage_run_id=replay.stage_run_id,
                state=replay.state,
                records=records,
            )
        )
    return items
