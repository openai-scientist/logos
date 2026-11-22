import asyncio
from datetime import UTC, datetime
from uuid import UUID

from fastapi import APIRouter, Depends, Request, Response
from fastapi.responses import StreamingResponse
from logos_contract import (
    CapabilityManifest,
    JobResult,
    LocalDatasetRegistered,
    LocalDatasetRegistration,
)
from pydantic import BaseModel, ValidationError
from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession

from management.core.errors import APIError
from management.datasets.dataset_ingest import (
    dataset_is_local,
    media_type_for,
    register_local_version,
)
from management.datasets.models import DatasetVersion
from management.db.session import get_db
from management.infra.file_store import attachment_headers
from management.projects.models import Project
from management.research.jobs import service
from management.research.jobs.models import RunnerJob
from management.research.models import ResearchRun, StageRun
from management.research.stage_runs import append_run_event
from management.runners import releases
from management.runners.models import Runner
from management.runners.schemas import LedgerHead, RunnerIdentity
from management.runners.service import RunnerCaller, require_local_runner, require_runner_caller

# Seconds between two looks at the queue while a claim call waits.
CLAIM_POLL_SECONDS = 0.5


router = APIRouter(prefix="/internal/runner", tags=["runner"])


async def _lock_result_job(
    db: AsyncSession, job_id: UUID, caller: RunnerCaller
) -> tuple[RunnerJob, tuple[ResearchRun, StageRun] | None]:
    owners = caller.owners()
    scope = None
    if caller.local:
        job = await service.get_job_of_runner(db, job_id, owners)
        if job.engine_key == "dataset":
            stage = await db.get(StageRun, job.stage_run_id)
            if stage is not None and stage.stage_key == "dataset":
                # Serialize sequence allocation with engine events before locking the job.
                run = await db.scalar(
                    select(ResearchRun)
                    .where(ResearchRun.id == stage.research_run_id)
                    .with_for_update()
                    .execution_options(populate_existing=True)
                )
                if run is not None:
                    scope = (run, stage)
    return await service.get_job_of_runner(db, job_id, owners, lock=True), scope


async def _dataset_review_changed(
    db: AsyncSession,
    scope: tuple[ResearchRun, StageRun] | None,
    job: RunnerJob,
    previous: str | None,
) -> None:
    if scope is None or job.review_state == previous or job.review_state is None:
        return
    run, stage = scope
    pending = job.review_state == "pending" or (
        await db.scalar(
            select(RunnerJob.id)
            .where(
                RunnerJob.stage_run_id == stage.id,
                RunnerJob.id != job.id,
                RunnerJob.review_state == "pending",
            )
            .limit(1)
        )
        is not None
    )
    append_run_event(
        db,
        run,
        stage,
        "dataset.local_node_review",
        {
            "job_id": str(job.id),
            "dataset_version_id": str(job.dataset_version_id),
            "review_state": job.review_state,
            "pending": pending,
        },
    )


@router.put("/capabilities", status_code=204)
async def capabilities(
    request: Request,
    caller: RunnerCaller = Depends(require_local_runner),
    db=Depends(get_db),
) -> Response:
    """Replace the manifest of every runner belonging to the authenticated caller."""
    try:
        manifest = CapabilityManifest.model_validate(await request.json())
    except (ValueError, ValidationError):
        raise APIError(
            422, "CAPABILITIES_INVALID", "Send a valid Local Node capability manifest."
        ) from None
    await db.execute(
        update(Runner)
        .where(Runner.id.in_(caller.owners()))
        .values(
            capabilities=manifest.model_dump(mode="json"),
            capabilities_updated_at=datetime.now(UTC),
        )
    )
    return Response(status_code=204)


@router.post("/jobs/claim")
async def claim(request: Request, caller: RunnerCaller = Depends(require_runner_caller)):
    """The caller's next job as `{job_id, request}`, or 204 when none came within the long-poll
    time. A local runner gets the jobs of its own datasets; the cloud worker, those of stored
    files."""
    settings = request.app.state.settings
    loop = asyncio.get_running_loop()
    deadline = loop.time() + settings.job_long_poll_seconds
    while True:
        # A short session per look: none stays open while the call waits.
        async with request.app.state.session_factory() as db:
            job = await service.claim_next(
                db, settings.job_claim_margin_seconds, settings.job_max_claims, caller.owners()
            )
            # Commit also when none is handed out: jobs finished as failed stay finished.
            payload = (
                {
                    "job_id": str(job.id),
                    "request": job.request
                    | (
                        {
                            "context": (
                                await service.local_job_context(db, request.app.state, job)
                            ).model_dump(mode="json", exclude_none=True)
                        }
                        if caller.local
                        else {}
                    ),
                    "engine_key": job.engine_key,
                }
                if job is not None
                else None
            )
            await db.commit()
            if payload is not None:
                return payload
        remaining = deadline - loop.time()
        if remaining <= 0:
            return Response(status_code=204)
        await asyncio.sleep(min(CLAIM_POLL_SECONDS, remaining))


@router.post("/jobs/{job_id}/result")
async def result(
    job_id: UUID,
    body: JobResult,
    caller: RunnerCaller = Depends(require_runner_caller),
    db=Depends(get_db),
) -> dict:
    """The job's result. A Local Node that paired with a key sends a signed receipt with every
    released result; the Platform keeps it as the next link of the Node's release chain and
    acknowledges it. Sending the same release again returns the same acknowledgement."""
    job, scope = await _lock_result_job(db, job_id, caller)
    previous = job.review_state
    owner = await db.scalar(
        select(DatasetVersion.runner_id).where(DatasetVersion.id == job.dataset_version_id)
    )
    runner = await db.get(Runner, owner) if owner is not None else None
    signed = runner is not None and runner.public_key is not None
    if signed:
        releases.validate_exploration_failure(job, body)
    if signed and body.receipt is not None:
        known = await releases.existing(db, body.receipt)
        if known is not None:
            if known.job_id != job.id or known.entry_hash != releases.entry_hash(body.receipt):
                raise APIError(
                    409, "RELEASE_CONFLICT", "Another release already has this release id"
                )
            return {
                "job_id": str(known.job_id),
                "state": "finished",
                "ack": releases.ack(known).model_dump(),
            }
    if signed and body.status == "done":
        if body.receipt is None:
            raise APIError(
                422, "RECEIPT_REQUIRED", "A paired Local Node must sign every released result"
            )
        if job.state != "running":
            service.finish(job, body)  # raises the usual 409
        release = await releases.append(db, runner, job, body)
        service.finish(job, body)
        await _dataset_review_changed(db, scope, job, previous)
        return {
            "job_id": str(job.id),
            "state": job.state,
            "ack": releases.ack(release).model_dump(),
        }
    if body.receipt is not None:
        raise APIError(422, "RECEIPT_UNEXPECTED", "Only a released result carries a receipt")
    service.finish(job, body)
    await _dataset_review_changed(db, scope, job, previous)
    return {"job_id": str(job.id), "state": job.state}


class ReviewHold(BaseModel, extra="forbid"):
    state: str = "pending"


@router.post("/jobs/{job_id}/review")
async def review(
    job_id: UUID,
    body: ReviewHold,
    caller: RunnerCaller = Depends(require_local_runner),
    db=Depends(get_db),
) -> dict[str, str]:
    """The Local Node holds this job's result until a person reviews it on the Node. The job is
    not handed out again; engines see `waiting="node_review"`."""
    if body.state != "pending":
        raise APIError(422, "REVIEW_STATE_INVALID", "Only state 'pending' can be reported")
    job, scope = await _lock_result_job(db, job_id, caller)
    previous = job.review_state
    service.hold_for_review(job)
    await _dataset_review_changed(db, scope, job, previous)
    return {"job_id": str(job.id), "review_state": "pending"}


@router.get("/releases/head")
async def release_head(
    caller: RunnerCaller = Depends(require_local_runner), db=Depends(get_db)
) -> LedgerHead:
    """The last release the Platform holds for this runner (or a signed-in device), to reconcile
    with the Node's ledger."""
    if caller.device_id is not None:
        sequence, entry_hash = await releases.device_head(db, caller.device_id)
        return LedgerHead(sequence=sequence, entry_hash=entry_hash)
    runner = await db.get(Runner, caller.runner_id)
    sequence, entry_hash = await releases.head(db, runner)
    return LedgerHead(sequence=sequence, entry_hash=entry_hash)


@router.get("/me")
async def me(
    caller: RunnerCaller = Depends(require_local_runner), db=Depends(get_db)
) -> RunnerIdentity:
    """Who the token belongs to. Also a heartbeat: every runner call marks the runner seen."""
    if caller.runner_id is None:
        raise APIError(400, "RUNNER_TOKEN_REQUIRED", "A signed-in device reads /node-auth/me")
    runner = await db.get(Runner, caller.runner_id)
    project = await db.get(Project, runner.project_id)
    return RunnerIdentity(
        runner_id=str(runner.id),
        project_id=str(runner.project_id),
        project_name=project.name if project is not None else "",
        name=runner.name,
    )


@router.get("/jobs/{job_id}/dataset")
async def dataset(
    job_id: UUID,
    request: Request,
    caller: RunnerCaller = Depends(require_runner_caller),
    db=Depends(get_db),
):
    """The stored file of the dataset version of a job that is running."""
    job = await service.get_job_of_runner(db, job_id, caller.owners())
    version = await db.scalar(
        select(DatasetVersion).where(DatasetVersion.id == job.dataset_version_id)
    )
    if version is not None and version.storage == "local":
        raise dataset_is_local()
    if job.state != "running":
        raise APIError(409, "JOB_NOT_RUNNING", "Only a claimed job can read its dataset")
    store = request.app.state.file_store
    if version is None or not await store.exists(version.storage_key):
        raise APIError(404, "NOT_FOUND", "Dataset version was not found")
    await db.commit()
    return StreamingResponse(
        store.open(version.storage_key),
        media_type=media_type_for(version.original_filename),
        headers={
            **attachment_headers(version.original_filename),
            "Content-Length": str(version.size_bytes),
        },
    )


@router.post("/datasets", status_code=201)
async def register_dataset(
    body: LocalDatasetRegistration,
    request: Request,
    caller: RunnerCaller = Depends(require_local_runner),
    db=Depends(get_db),
) -> LocalDatasetRegistered:
    """A local runner tells the Platform about a file that stays on its machine: a new dataset in
    the runner's project, or a new version of one of that project's datasets."""
    if caller.device_id is not None:
        # A signed-in device names the project; it must be connected and approved there.
        runner = None
        if body.project_id is not None:
            runner = await db.scalar(
                select(Runner).where(
                    Runner.id.in_(caller.runner_ids), Runner.project_id == UUID(body.project_id)
                )
            )
        if runner is None:
            raise APIError(
                403,
                "PROJECT_NOT_CONNECTED",
                "Connect this Local Node to the project, and wait for approval, first",
            )
    else:
        runner = await db.get(Runner, caller.runner_id)
    dataset, version = await register_local_version(
        db,
        project_id=runner.project_id,
        user_id=runner.created_by_user_id,
        runner_id=runner.id,
        registration=body,
        request_id=getattr(request.state, "request_id", None),
    )
    return LocalDatasetRegistered(
        dataset_id=str(dataset.id),
        dataset_version_id=str(version.id),
        version_number=version.version_number,
    )
