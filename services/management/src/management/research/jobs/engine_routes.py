from uuid import UUID

from fastapi import APIRouter, Depends, Request
from logos_contract import (
    EnvelopeEntry,
    EnvelopeReceipt,
    JobRequest,
    JobState,
    UnsealRequest,
    UnsealResult,
    paths,
)
from logos_contract.artifacts import ProjectViews
from logos_contract.jobs import input_digest
from sqlalchemy import select

from management.core.engine_auth import require_engine_service
from management.core.errors import APIError
from management.datasets.governance import ensure_data_use
from management.datasets.models import DatasetVersion
from management.db.session import get_db
from management.research.jobs import envelope, scan_rules, service
from management.research.jobs.envelope_models import EnvelopeUnseal
from management.research.models import ResearchRun, StageRun
from management.research.project_artifact import live_project_views
from management.research.seal import run_split_digest, sealed_outcomes

# A stage run in one of these states is over: it takes no new work.
CLOSED_STAGE_STATUSES = ("ACCEPTED", "SUPERSEDED", "STOPPED", "FAILED")

router = APIRouter(
    prefix="/internal/engines/{engine_key}/runs/{stage_run_id}/jobs",
    tags=["engine jobs"],
    dependencies=[Depends(require_engine_service)],
)


@router.post("", status_code=201)
async def submit(
    engine_key: str,
    stage_run_id: UUID,
    body: JobRequest,
    request: Request,
    db=Depends(get_db, scope="function"),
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
    await ensure_data_use(db, run.project_id, version.dataset_id)
    body = body.model_copy(update={"disclosure": version.disclosure})
    if body.table is not None:
        bound = await _bound_to_run(db, request, engine_key, run, body.table)
        body = body.model_copy(update={"table": bound})
    if body.bundle is not None:
        # The bundle reads the exploration rows of the run's split, for every stage: the digest
        # is the Platform's, never the stage's. A run with no split gets none, and the runner
        # computes nothing.
        digest = await run_split_digest(db, request.app.state, run)
        # A confirm bundle reads the confirmation rows only for code a commit of the envelope
        # names; the SHA-256 the runner compares is the Platform's, never the stage's.
        commit = None
        if body.bundle.purpose == "confirm":
            run = await envelope.lock_run(db, stage)
            commit = await envelope.commit_for_confirm(
                db, request.app.state, run, body.bundle.code, input_digest(body.bundle)
            )
        bound = body.bundle.model_copy(
            update={"split_mask_sha256": digest, "commit_sha256": commit}
        )
        body = body.model_copy(update={"bundle": bound})
    job = service.add_job(db, stage_run_id=stage.id, engine_key=engine_key, request=body)
    await db.flush()
    return {"job_id": str(job.id)}


#: The stage that draws the split: its calls name the split they are making, not the run's.
SPLIT_AUTHOR = "dataset"


async def _bound_to_run(db, request: Request, engine_key: str, run: ResearchRun, table):
    """The table ask with what only the Platform knows: the run's split (that of the data card
    the case names), which every split a call names must match, and whether the run was
    unsealed, read from the Platform's unseal records. A stage can say it is sealed when it is
    not, never the reverse."""
    unsealed = await db.scalar(
        select(EnvelopeUnseal.id).where(EnvelopeUnseal.research_run_id == run.id).limit(1)
    )
    return table.model_copy(
        update={
            "blind_outcomes": sorted(
                {*table.blind_outcomes, *await sealed_outcomes(db, request.app.state, run)}
            ),
            "split_mask_sha256": None
            if engine_key == SPLIT_AUTHOR
            else await run_split_digest(db, request.app.state, run),
            "unsealed": table.unsealed and unsealed is not None,
        }
    )


@router.get("/{job_id}")
async def poll(
    engine_key: str,
    stage_run_id: UUID,
    job_id: UUID,
    request: Request,
    db=Depends(get_db, scope="function"),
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
    engine_key: str,
    stage_run_id: UUID,
    body: EnvelopeEntry,
    request: Request,
    db=Depends(get_db, scope="function"),
) -> EnvelopeReceipt:
    """Hold one program result in the envelope. The same result again returns the same receipt."""
    stage = await _open_stage(db, engine_key, stage_run_id)
    run = await envelope.lock_run(db, stage)
    return await envelope.post_entry(db, request.app.state, run, body)


@callback_router.post(paths.CALLBACK_UNSEAL)
async def unseal_envelope(
    engine_key: str,
    stage_run_id: UUID,
    body: UnsealRequest,
    request: Request,
    db=Depends(get_db, scope="function"),
) -> UnsealResult:
    """Release every result of a lock at once. A second unseal returns the first answer."""
    stage = await _open_stage(db, engine_key, stage_run_id)
    run = await envelope.lock_run(db, stage)
    return await envelope.unseal(db, request.app.state, run, body, stage)


@callback_router.get(paths.CALLBACK_PROJECT_VIEW)
async def project_view(
    engine_key: str,
    stage_run_id: UUID,
    db=Depends(get_db, scope="function"),
) -> ProjectViews:
    """The project's records as they stand now, in the form a stage may see (read only). A closed
    stage run may still read."""
    stage = await db.scalar(
        select(StageRun).where(StageRun.id == stage_run_id, StageRun.engine_key == engine_key)
    )
    if stage is None:
        raise APIError(404, "NOT_FOUND", "Stage run was not found")
    run = await db.get(ResearchRun, stage.research_run_id)
    return await live_project_views(db, run, stage.stage_key)
