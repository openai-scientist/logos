from datetime import UTC, datetime, timedelta
from uuid import UUID

from logos_contract import JobRequest, JobResult, JobState
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from management.core.errors import APIError
from management.datasets.models import DatasetVersion
from management.research.jobs.models import RunnerJob
from management.runners.service import cloud_worker_online


async def get_job(db: AsyncSession, job_id: UUID, *, lock: bool = False) -> RunnerJob:
    query = select(RunnerJob).where(RunnerJob.id == job_id)
    if lock:
        query = query.with_for_update().execution_options(populate_existing=True)
    job = await db.scalar(query)
    if job is None:
        raise APIError(404, "JOB_NOT_FOUND", "Job was not found")
    return job


async def get_stored_job(db: AsyncSession, job_id: UUID, *, lock: bool = False) -> RunnerJob:
    """The job of a Platform-stored file, for the cloud worker; any other job gets 404."""
    job = await get_job(db, job_id, lock=lock)
    stored = await db.scalar(
        select(DatasetVersion.storage_key).where(DatasetVersion.id == job.dataset_version_id)
    )
    if stored is None:
        raise APIError(404, "JOB_NOT_FOUND", "Job was not found")
    return job


def add_job(
    db: AsyncSession, *, stage_run_id: UUID, engine_key: str, request: JobRequest
) -> RunnerJob:
    job = RunnerJob(
        stage_run_id=stage_run_id,
        engine_key=engine_key,
        dataset_version_id=UUID(request.dataset_version_id),
        kind=request.kind,
        request=request.model_dump(mode="json", by_alias=True),
    )
    db.add(job)
    return job


def _stale(job: RunnerJob, now: datetime, margin_seconds: int) -> bool:
    """True when a running job outlived its own time limit plus the margin."""
    claimed = job.claimed_at
    if claimed is None:
        return True
    if claimed.tzinfo is None:
        claimed = claimed.replace(tzinfo=UTC)
    limit = JobRequest.model_validate(job.request).limits.max_seconds
    return claimed + timedelta(seconds=limit + margin_seconds) < now


#: Jobs one claim locks and reads at most.
CLAIM_SCAN = 100


async def claim_next(db: AsyncSession, margin_seconds: int, max_claims: int) -> RunnerJob | None:
    """The oldest job of a Platform-stored file that is queued, or running past its time limit
    plus the margin; it becomes running. A stale job that was already claimed `max_claims` times
    is finished as failed."""
    now = datetime.now(UTC)
    mine = DatasetVersion.storage_key.is_not(None)

    def pick(*where, limit: int):
        return (
            select(RunnerJob)
            .join(DatasetVersion, DatasetVersion.id == RunnerJob.dataset_version_id)
            .where(mine, *where)
            .order_by(RunnerJob.created_at)
            .limit(limit)
            .with_for_update(skip_locked=True, of=RunnerJob)
        )

    # The oldest queued job, and the running ones past the margin that may be stale: a bounded
    # number is locked and read on each poll, not every job waiting.
    queued = list(await db.scalars(pick(RunnerJob.state == "queued", limit=1)))
    late = await db.scalars(
        pick(
            RunnerJob.state == "running",
            RunnerJob.claimed_at < now - timedelta(seconds=margin_seconds),
            limit=CLAIM_SCAN,
        )
    )
    candidates = sorted([*queued, *late], key=lambda job: job.created_at)
    for job in candidates:
        if job.state == "running":
            if not _stale(job, now, margin_seconds):
                continue
            if job.attempts >= max_claims:
                finish(
                    job,
                    JobResult(
                        status="failed_technical",
                        error="StaleClaim in claim",
                        runner_version="platform",
                    ),
                )
                continue
        job.state = "running"
        job.claimed_at = now
        job.attempts += 1
        return job
    return None


def require_claimed(job: RunnerJob) -> None:
    if job.state == "finished":
        raise APIError(409, "JOB_FINISHED", "This job already has a result")
    if job.state != "running":
        raise APIError(409, "JOB_NOT_CLAIMED", "Only a claimed job can take a result")


def finish(job: RunnerJob, result: JobResult) -> None:
    require_claimed(job)
    job.result = result.model_dump(mode="json", by_alias=True)
    job.state = "finished"


async def job_state(db: AsyncSession, job: RunnerJob, offline_after_seconds: int) -> JobState:
    """A queued job says `runner_offline` while the cloud worker has not called the Platform for
    `offline_after_seconds` (or never did)."""
    waiting = None
    if job.state == "queued" and not await cloud_worker_online(db, offline_after_seconds):
        waiting = "runner_offline"
    return JobState(
        job_id=str(job.id),
        state=job.state,
        result=JobResult.model_validate(job.result) if job.result is not None else None,
        waiting=waiting,
    )
