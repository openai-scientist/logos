from uuid import UUID

from fastapi import APIRouter, Depends, Request
from logos_contract import (
    EXECUTION_RESULTS,
    EnvelopeEntry,
    EnvelopeReceipt,
    JobRequest,
    JobState,
    UnsealRequest,
    UnsealResult,
    paths,
)
from logos_contract.handoff import content_hash
from sqlalchemy import select

from management.core.engine_auth import require_engine_service
from management.core.errors import APIError
from management.datasets.models import DatasetVersion
from management.db.session import get_db
from management.research.jobs import envelope, scan_rules, service
from management.research.models import ResearchRun, StageRun

# A stage run in one of these states is over: it takes no new work.
CLOSED_STAGE_STATUSES = ("ACCEPTED", "SUPERSEDED", "STOPPED", "FAILED")

router = APIRouter(
    prefix="/internal/engines/{engine_key}/runs/{stage_run_id}/jobs",
    tags=["engine jobs"],
    dependencies=[Depends(require_engine_service)],
)


@router.post("", status_code=201)
async def submit(
    engine_key: str, stage_run_id: UUID, body: JobRequest, request: Request, db=Depends(get_db)
) -> dict[str, str]:
    stage = await db.scalar(
        select(StageRun).where(StageRun.id == stage_run_id, StageRun.engine_key == engine_key)
    )
    if stage is None:
        raise APIError(404, "NOT_FOUND", "Stage run was not found")
    if stage.status in CLOSED_STAGE_STATUSES:
        raise APIError(409, "STAGE_CLOSED", "Stage run is closed")
    run = await db.get(ResearchRun, stage.research_run_id)
    if run.dataset_version_id is None or body.dataset_version_id != str(run.dataset_version_id):
        raise APIError(
            409,
            "JOB_DATASET_MISMATCH",
            "The job names a dataset version that is not the run's. Use the run's dataset version.",
        )
    if why := await scan_rules.refusal(db, engine_key, run, body):
        raise APIError(403, "SCAN_NOT_ALLOWED", why)
    # The level of disclosure comes from the dataset version, never from the engine's body.
    version = await db.get(DatasetVersion, UUID(body.dataset_version_id))
    if version.storage == "local" and body.kind == "execution":
        ask = body.execution
        if (
            engine_key != EXECUTION_RESULTS.split(".")[0]
            or ask is None
            or ask.lock is None
            or body.snapshot_sha256 != version.sha256
            or ask.lock.spec_hash != content_hash(ask.plan)
            or ask.plan.pinned.get(ask.snapshot.id) != content_hash(ask.snapshot)
        ):
            raise APIError(
                409,
                "EXECUTION_LOCK_MISMATCH",
                "Send the accepted plan and lock for this dataset snapshot.",
            )
        accepted = await envelope.check_lock(
            db, request.app.state, run, ask.lock.id, ask.lock.spec_hash
        )
        if accepted != ask.lock:
            raise APIError(
                409, "EXECUTION_LOCK_MISMATCH", "Send the lock as accepted in Experiment Design."
            )
    body = body.model_copy(update={"disclosure": version.disclosure})
    job = service.add_job(db, stage_run_id=stage.id, engine_key=engine_key, request=body)
    await db.flush()
    return {"job_id": str(job.id)}


@router.get("/{job_id}")
async def poll(
    engine_key: str, stage_run_id: UUID, job_id: UUID, request: Request, db=Depends(get_db)
) -> JobState:
    job = await service.get_job(db, job_id)
    if job.stage_run_id != stage_run_id or job.engine_key != engine_key:
        raise APIError(404, "JOB_NOT_FOUND", "Job was not found")
    return await service.job_state(db, job, request.app.state.settings.runner_offline_after_seconds)


callback_router = APIRouter(
    prefix=paths.PLATFORM_ENGINE_RUN_BASE,
    tags=["engine jobs"],
    dependencies=[Depends(require_engine_service)],
)


async def _open_stage(db, engine_key: str, stage_run_id: UUID):
    stage = await db.scalar(
        select(StageRun).where(StageRun.id == stage_run_id, StageRun.engine_key == engine_key)
    )
    if stage is None:
        raise APIError(404, "NOT_FOUND", "Stage run was not found")
    if stage.status in CLOSED_STAGE_STATUSES:
        raise APIError(409, "STAGE_CLOSED", "Stage run is closed")
    return stage


@callback_router.post(paths.CALLBACK_ENVELOPE)
async def post_envelope(
    engine_key: str, stage_run_id: UUID, body: EnvelopeEntry, request: Request, db=Depends(get_db)
) -> EnvelopeReceipt:
    """Hold one program result in the envelope. The same result again returns the same receipt."""
    stage = await _open_stage(db, engine_key, stage_run_id)
    run = await envelope.lock_run(db, stage)
    return await envelope.post_entry(db, request.app.state, run, body)


@callback_router.post(paths.CALLBACK_UNSEAL)
async def unseal_envelope(
    engine_key: str, stage_run_id: UUID, body: UnsealRequest, request: Request, db=Depends(get_db)
) -> UnsealResult:
    """Release every result of a lock at once. A second unseal returns the first answer."""
    stage = await _open_stage(db, engine_key, stage_run_id)
    run = await envelope.lock_run(db, stage)
    return await envelope.unseal(db, request.app.state, run, body)
