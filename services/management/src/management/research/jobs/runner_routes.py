import asyncio
from uuid import UUID

from fastapi import APIRouter, Depends, Request, Response
from fastapi.responses import StreamingResponse
from logos_contract import JobResult
from sqlalchemy import select

from management.core.errors import APIError
from management.core.security import service_key_matches
from management.datasets.dataset_ingest import media_type_for
from management.datasets.models import DatasetVersion
from management.db.session import get_db
from management.infra.file_store import attachment_headers
from management.research.jobs import service

# Seconds between two looks at the queue while a claim call waits.
CLAIM_POLL_SECONDS = 0.5


def require_runner_service(request: Request) -> None:
    """Runner-to-Platform calls carry the runner's own service key."""
    key = request.app.state.settings.runner_service_key
    if not service_key_matches(
        key.get_secret_value() if key else None, request.headers.get("X-Service-Key")
    ):
        raise APIError(401, "SERVICE_KEY_INVALID", "A valid service key is required")


router = APIRouter(
    prefix="/internal/runner/jobs",
    tags=["runner"],
    dependencies=[Depends(require_runner_service)],
)


@router.post("/claim")
async def claim(request: Request):
    """The next job as `{job_id, request}`, or 204 when none came within the long-poll time."""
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


@router.post("/{job_id}/result")
async def result(job_id: UUID, body: JobResult, db=Depends(get_db)) -> dict[str, str]:
    job = await service.get_job(db, job_id, lock=True)
    service.finish(job, body)
    return {"job_id": str(job.id), "state": job.state}


@router.get("/{job_id}/dataset")
async def dataset(job_id: UUID, request: Request, db=Depends(get_db)):
    """The stored file of the dataset version of a job that is running."""
    job = await service.get_job(db, job_id)
    if job.kind == "dry_run":
        raise APIError(
            409,
            "JOB_HAS_NO_DATASET",
            "A dry run runs on a synthetic copy built from the data card. "
            "Do not ask for the dataset file.",
        )
    if job.state != "running":
        raise APIError(409, "JOB_NOT_RUNNING", "Only a claimed job can read its dataset")
    version = await db.scalar(
        select(DatasetVersion).where(DatasetVersion.id == job.dataset_version_id)
    )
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
