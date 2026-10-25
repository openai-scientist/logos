from datetime import UTC, datetime, timedelta
from uuid import UUID

from logos_contract import JobRequest, JobResult, JobState
from sqlalchemy import and_, or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from management.core.errors import APIError
from management.research.jobs.models import RunnerJob


async def get_job(db: AsyncSession, job_id: UUID, *, lock: bool = False) -> RunnerJob:
    query = select(RunnerJob).where(RunnerJob.id == job_id)
    if lock:
        query = query.with_for_update().execution_options(populate_existing=True)
    job = await db.scalar(query)
    if job is None:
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


async def claim_next(db: AsyncSession, margin_seconds: int, max_claims: int) -> RunnerJob | None:
    """The oldest job that is queued, or running past its time limit plus the margin; it becomes
    running. A stale job that was already claimed `max_claims` times is finished as failed."""
    now = datetime.now(UTC)
    candidates = await db.scalars(
        select(RunnerJob)
        .where(
            or_(
                RunnerJob.state == "queued",
                and_(
                    RunnerJob.state == "running",
                    RunnerJob.claimed_at < now - timedelta(seconds=margin_seconds),
                ),
            )
        )
        .order_by(RunnerJob.created_at)
        .with_for_update(skip_locked=True)
    )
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


def finish(job: RunnerJob, result: JobResult) -> None:
    if job.state == "finished":
        raise APIError(409, "JOB_FINISHED", "This job already has a result")
    if job.state != "running":
        raise APIError(409, "JOB_NOT_CLAIMED", "Only a claimed job can take a result")
    job.result = result.model_dump(mode="json", by_alias=True)
    job.state = "finished"


def job_state(job: RunnerJob) -> JobState:
    return JobState(
        job_id=str(job.id),
        state=job.state,
        result=JobResult.model_validate(job.result) if job.result is not None else None,
    )
