import asyncio
from uuid import UUID

from fastapi import APIRouter, Depends, Request, Response
from fastapi.responses import StreamingResponse
from logos_contract import JobResult
from sqlalchemy import select

from management.core.errors import APIError
from management.datasets.dataset_ingest import media_type_for
from management.datasets.governance import ensure_data_use
from management.datasets.models import DatasetVersion
from management.db.session import get_db
from management.infra.file_store import attachment_headers
from management.research.jobs import envelope, service
from management.research.models import ResearchRun, StageRun
from management.runners.service import require_cloud_worker

# Seconds between two looks at the queue while a claim call waits.
CLAIM_POLL_SECONDS = 0.5


router = APIRouter(
    prefix="/internal/runner", tags=["runner"], dependencies=[Depends(require_cloud_worker)]
)


@router.post("/jobs/claim")
async def claim(request: Request):
    """The cloud worker's next job as `{job_id, request}`, or 204 when none came within the
    long-poll time."""
    settings = request.app.state.settings
    loop = asyncio.get_running_loop()
    deadline = loop.time() + settings.job_long_poll_seconds
    while True:
        # A short session per look: none stays open while the call waits.
        async with request.app.state.session_factory() as db:
            job = await service.claim_next(
                db, settings.job_claim_margin_seconds, settings.job_max_claims
            )
            # Commit also when none is handed out: jobs finished as failed stay finished.
            payload = {"job_id": str(job.id), "request": job.request} if job is not None else None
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
    request: Request,
    db=Depends(get_db, scope="function"),
) -> dict[str, str]:
    job = await service.get_stored_job(db, job_id, lock=True)
    if envelope.is_confirm(job.request):
        # The result of a confirm bundle goes into the envelope; the job keeps a receipt only.
        service.require_claimed(job)
        receipt = await envelope.hold_confirm(db, request.app.state, job, body)
        # The poll shows the execution status and a closed failure word: no text, count or value.
        body = JobResult(
            status=body.status,
            runner_version=body.runner_version,
            receipt=receipt,
            confirm_failure=envelope.confirm_failure(body),
        )
    service.finish(job, body)
    return {"job_id": str(job.id), "state": job.state}


@router.get("/jobs/{job_id}/dataset")
async def dataset(
    job_id: UUID,
    request: Request,
    db=Depends(get_db, scope="function"),
):
    """The stored file of the dataset version of a job that is running."""
    job = await service.get_stored_job(db, job_id)
    version = await db.scalar(
        select(DatasetVersion).where(DatasetVersion.id == job.dataset_version_id)
    )
    if job.state != "running":
        raise APIError(409, "JOB_NOT_RUNNING", "Only a claimed job can read its dataset")
    project_id = await db.scalar(
        select(ResearchRun.project_id)
        .join(StageRun, StageRun.research_run_id == ResearchRun.id)
        .where(StageRun.id == job.stage_run_id)
    )
    if version is not None and project_id is not None:
        await ensure_data_use(db, project_id, version.dataset_id)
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
