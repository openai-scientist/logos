from datetime import UTC, datetime, timedelta
from uuid import UUID

from logos_contract import JobRequest, JobResult, JobState
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from management.core.errors import APIError
from management.datasets.models import DatasetVersion
from management.research.jobs.models import RunnerJob
from management.runners.models import Runner
from management.runners.service import cloud_worker_online, is_online


async def get_job(db: AsyncSession, job_id: UUID, *, lock: bool = False) -> RunnerJob:
    query = select(RunnerJob).where(RunnerJob.id == job_id)
    if lock:
        query = query.with_for_update().execution_options(populate_existing=True)
    job = await db.scalar(query)
    if job is None:
        raise APIError(404, "JOB_NOT_FOUND", "Job was not found")
    return job


async def get_job_of_runner(
    db: AsyncSession, job_id: UUID, runner_id: UUID | None, *, lock: bool = False
) -> RunnerJob:
    """The job, for the caller it belongs to: the local runner that holds the dataset file, or
    (`runner_id` None) the cloud worker for a Platform-stored file. Any other caller gets 404."""
    job = await get_job(db, job_id, lock=lock)
    owner = await db.scalar(
        select(DatasetVersion.runner_id).where(DatasetVersion.id == job.dataset_version_id)
    )
    if owner != runner_id:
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


async def claim_next(
    db: AsyncSession, margin_seconds: int, max_claims: int, runner_id: UUID | None = None
) -> RunnerJob | None:
    """The oldest job of the caller that is queued, or running past its time limit plus the
    margin; it becomes running. The caller is a local runner, which gets the jobs of its own
    datasets, or (`runner_id` None) the cloud worker, which gets those of Platform-stored files.
    A stale job that was already claimed `max_claims` times is finished as failed."""
    now = datetime.now(UTC)
    mine = (
        DatasetVersion.storage == "platform"
        if runner_id is None
        else DatasetVersion.runner_id == runner_id
    )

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
    """A queued job says `runner_offline` while nobody online can run it: for a local dataset its
    runner is revoked or has not called the Platform for `offline_after_seconds`; for a stored file
    the cloud worker has not called for that long (or never did)."""
    waiting = None
    if job.state == "queued":
        runner_id = await db.scalar(
            select(DatasetVersion.runner_id).where(DatasetVersion.id == job.dataset_version_id)
        )
        if runner_id is not None:
            runner = await db.get(Runner, runner_id)
            if runner is None or not is_online(runner, offline_after_seconds):
                waiting = "runner_offline"
        elif not await cloud_worker_online(db, offline_after_seconds):
            waiting = "runner_offline"
    return JobState(
        job_id=str(job.id),
        state=job.state,
        result=JobResult.model_validate(job.result) if job.result is not None else None,
        waiting=waiting,
    )
