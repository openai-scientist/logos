"""Replay of the analysis jobs of a run: queue the stored, sealed request again and compare the
two results. The comparison runs when a replay is read; no stored result is rewritten."""

import math
from typing import Any
from uuid import UUID

from logos_contract import JobResult
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from management.research.jobs.models import RunnerJob
from management.research.models import StageRun
from management.research.schemas.replay import ReplayItem, ReplayRecord

REL_TOLERANCE = 1e-9
ABS_TOLERANCE = 1e-12


def _is_number(value: Any) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool)


def _differences(old: Any, new: Any, path: str, found: list[str]) -> None:
    """Append one line per difference between two JSON values: dicts by key, lists by position
    and length, floats within tolerance, everything else exactly."""
    if isinstance(old, dict) and isinstance(new, dict):
        for key in sorted(old.keys() | new.keys()):
            _differences(old.get(key), new.get(key), f"{path}.{key}" if path else key, found)
    elif isinstance(old, list) and isinstance(new, list):
        if len(old) != len(new):
            found.append(f"{path}.length: {len(old)} -> {len(new)}")
        for index, (a, b) in enumerate(zip(old, new, strict=False)):
            _differences(a, b, f"{path}.{index}", found)
    elif _is_number(old) and _is_number(new):
        if not math.isclose(old, new, rel_tol=REL_TOLERANCE, abs_tol=ABS_TOLERANCE):
            found.append(f"{path}: {old} -> {new}")
    elif type(old) is not type(new) or old != new:
        found.append(f"{path}: {old} -> {new}")


def compare(source: JobResult, replay: JobResult) -> dict[str, list[str]]:
    """The differences per experiment id; an empty list means every number came back the same."""
    old = {row.experiment_id: row for row in source.rows}
    new = {row.experiment_id: row for row in replay.rows}
    if replay.status == "failed_technical":
        return {key: [f"error: {replay.error}"] for key in old}
    shared: list[str] = []
    _differences(source.status, replay.status, "job.status", shared)
    _differences(source.split_mask_sha256, replay.split_mask_sha256, "split_mask_sha256", shared)
    result: dict[str, list[str]] = {}
    for key in sorted(old.keys() | new.keys()):
        if key not in new:
            result[key] = ["row: present -> missing"]
        elif key not in old:
            result[key] = ["row: missing -> present"]
        else:
            result[key] = []
            _differences(
                old[key].model_dump(mode="json"), new[key].model_dump(mode="json"), "", result[key]
            )
        result[key].extend(shared)
    return result


async def replay_sources(db: AsyncSession, run_id: UUID) -> list[RunnerJob]:
    """Per stage run of the run (superseded attempts excluded), its latest finished `execute` job
    that is not itself a replay and whose result is `done`: only a computed result is worth
    comparing."""
    jobs = await db.scalars(
        select(RunnerJob)
        .join(StageRun, StageRun.id == RunnerJob.stage_run_id)
        .where(
            StageRun.research_run_id == run_id,
            StageRun.status != "SUPERSEDED",
            RunnerJob.kind == "execute",
            RunnerJob.state == "finished",
            RunnerJob.replay_of_job_id.is_(None),
        )
        .order_by(RunnerJob.created_at.desc())
    )
    latest: dict[UUID, RunnerJob] = {}
    for job in jobs:
        if (job.result or {}).get("status") == "done":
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
        prefix = f"{stage.engine_run_id or stage.id}/"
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
                status=(replay.result or {}).get("status"),
                records=records,
            )
        )
    return items
