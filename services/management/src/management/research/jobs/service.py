from datetime import UTC, datetime, timedelta
from uuid import UUID

from logos_contract import JobContext, JobRequest, JobResult, JobState
from sqlalchemy import and_, or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from management.core.errors import APIError
from management.datasets.models import DatasetVersion
from management.research.engines.client import EngineError
from management.research.jobs.models import RunnerJob
from management.research.models import ResearchRun, StageRun
from management.runners.models import Runner
from management.runners.service import is_online


async def get_job(db: AsyncSession, job_id: UUID, *, lock: bool = False) -> RunnerJob:
    query = select(RunnerJob).where(RunnerJob.id == job_id)
    if lock:
        query = query.with_for_update().execution_options(populate_existing=True)
    job = await db.scalar(query)
    if job is None:
        raise APIError(404, "JOB_NOT_FOUND", "Job was not found")
    return job


async def get_job_of_runner(
    db: AsyncSession, job_id: UUID, owners: list[UUID] | None, *, lock: bool = False
) -> RunnerJob:
    """The job, for the caller it belongs to: the local runner that holds the dataset file, or
    (`runner_id` None) the cloud worker for a Platform-stored file. Any other caller gets 404."""
    job = await get_job(db, job_id, lock=lock)
    owner = await db.scalar(
        select(DatasetVersion.runner_id).where(DatasetVersion.id == job.dataset_version_id)
    )
    if owner is not None if owners is None else owner not in owners:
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


async def claim_next(
    db: AsyncSession, margin_seconds: int, max_claims: int, owners: list[UUID] | None = None
) -> RunnerJob | None:
    """The oldest job of the caller that is queued, or running past its time limit plus the
    margin; it becomes running. The caller is a local runner, which gets the jobs of its own
    datasets, or (`runner_id` None) the cloud worker, which gets those of Platform-stored files.
    A stale job that was already claimed `max_claims` times is finished as failed."""
    now = datetime.now(UTC)
    if owners is not None and not owners:
        return None
    mine = (
        DatasetVersion.storage == "platform"
        if owners is None
        else DatasetVersion.runner_id.in_(owners)
    )
    candidates = await db.scalars(
        select(RunnerJob)
        .join(DatasetVersion, DatasetVersion.id == RunnerJob.dataset_version_id)
        .where(
            mine,
            or_(
                RunnerJob.state == "queued",
                and_(
                    RunnerJob.state == "running",
                    RunnerJob.claimed_at < now - timedelta(seconds=margin_seconds),
                ),
            ),
        )
        .order_by(RunnerJob.created_at)
        .with_for_update(skip_locked=True, of=RunnerJob)
    )
    for job in candidates:
        if job.state == "running":
            # A result held for review on the Local Node is not lost; never hand it out again.
            if job.review_state == "pending" or not _stale(job, now, margin_seconds):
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
    job.result = result.model_dump(mode="json", by_alias=True, exclude={"receipt"})
    job.state = "finished"
    if job.review_state == "pending":
        job.review_state = "resolved"


def hold_for_review(job: RunnerJob) -> None:
    """The Local Node holds this job's result until a person reviews it there."""
    if job.state == "finished":
        raise APIError(409, "JOB_FINISHED", "This job already has a result")
    if job.state != "running":
        raise APIError(409, "JOB_NOT_CLAIMED", "Only a claimed job can wait for review")
    job.review_state = "pending"


async def job_state(db: AsyncSession, job: RunnerJob, offline_after_seconds: int) -> JobState:
    """A queued job of a local dataset says `runner_offline` while its runner is revoked or has
    not called the Platform for `offline_after_seconds`; a running one whose result waits for a
    person on the Local Node says `release_review`."""
    waiting = None
    if job.state == "running" and job.review_state == "pending":
        waiting = "node_review"
    if job.state == "queued":
        runner_id = await db.scalar(
            select(DatasetVersion.runner_id).where(DatasetVersion.id == job.dataset_version_id)
        )
        if runner_id is not None:
            runner = await db.get(Runner, runner_id)
            if runner is None or not is_online(runner, offline_after_seconds):
                waiting = "runner_offline"
    return JobState(
        job_id=str(job.id),
        state=job.state,
        result=JobResult.model_validate(job.result) if job.result is not None else None,
        waiting=waiting,
    )


async def local_job_context(db: AsyncSession, app_state, job: RunnerJob) -> JobContext:
    """Build safe display metadata for the Local Node claim response."""
    stage = await db.get(StageRun, job.stage_run_id)
    run = await db.get(ResearchRun, stage.research_run_id) if stage is not None else None
    if stage is None or run is None:
        return JobContext(run_id=str(job.stage_run_id), stage=job.engine_key)

    steps = []
    try:
        steps = (await app_state.engines.get(job.engine_key).capabilities()).steps
    except (EngineError, KeyError):
        pass
    step = next((item for item in steps if item.step_key == stage.step_key), None)
    return JobContext(
        run_id=str(run.id),
        stage=stage.stage_key,
        step_key=stage.step_key,
        step_index=step.order if step else None,
        steps_total=len(steps) or None,
        step_label=step.label if step else None,
    )
