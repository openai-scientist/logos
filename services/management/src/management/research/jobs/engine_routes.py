from uuid import UUID

from fastapi import APIRouter, Depends, Request
from logos_contract import (
    BundleSeal,
    BundleSealed,
    EnvelopeEntry,
    EnvelopeReceipt,
    JobRequest,
    JobState,
    UnsealRequest,
    UnsealResult,
    paths,
)
from logos_contract.artifacts import (
    DATASET_DATA_CARD,
    EXPERIMENT_DESIGN_EXPERIMENT_INDEX,
    DataCard,
    ExperimentIndex,
)
from sqlalchemy import select

from management.core.engine_auth import require_engine_service
from management.core.errors import APIError
from management.datasets.models import DatasetVersion
from management.db.session import get_db
from management.research.case import load
from management.research.jobs import envelope, service
from management.research.jobs.models import ResearchBundleSeal, ResearchSeal, RunnerJob
from management.research.models import ResearchRun, StageRun
from management.research.seal import seal_of_run, sealed_artifact

# A stage run in one of these states is over: it takes no new work.
CLOSED_STAGE_STATUSES = ("ACCEPTED", "SUPERSEDED", "STOPPED", "FAILED")

router = APIRouter(
    prefix="/internal/engines/{engine_key}/runs/{stage_run_id}/jobs",
    tags=["engine jobs"],
    dependencies=[Depends(require_engine_service)],
)


async def _execute_request(db, request: Request, run, body: JobRequest) -> JobRequest:
    """An execute job: the sealed spec, card and snapshot replace what the engine sent."""
    seal = await seal_of_run(db, run, body.seal_id)
    if seal is None or seal.spec_sha256 != body.spec_sha256:
        raise APIError(
            409,
            "SEAL_MISMATCH",
            "The job names a seal that is not a seal of this run, or a spec that differs from "
            "the sealed one. Use the run's seal and its spec_sha256 from params.seal.",
        )
    # The engine's spec, card and snapshot are not trusted: the job carries the sealed ones.
    spec = await sealed_artifact(
        db,
        request.app.state,
        run,
        EXPERIMENT_DESIGN_EXPERIMENT_INDEX,
        seal.spec_sha256,
        ExperimentIndex,
    )
    card = await sealed_artifact(
        db, request.app.state, run, DATASET_DATA_CARD, seal.card_sha256, DataCard
    )
    if spec is None or card is None:
        raise APIError(
            409,
            "SEAL_MISMATCH",
            "The sealed analysis spec or data card is missing or unreadable. "
            "Redo the experiment design stage, then accept it.",
        )
    for bundle in body.bundles:
        sealed_bundle = await db.scalar(
            select(ResearchBundleSeal.id).where(
                ResearchBundleSeal.seal_id == seal.id,
                ResearchBundleSeal.experiment_id == bundle.experiment_id,
                ResearchBundleSeal.sha256 == bundle.sha256,
            )
        )
        if sealed_bundle is None:
            raise APIError(
                409,
                "BUNDLE_NOT_SEALED",
                f"The bundle for {bundle.experiment_id} is not sealed with this sha256. "
                "Seal the bundles before the execute job and send the sealed code.",
            )
    sealed = body.model_copy(
        update={
            "spec": spec,
            "card": card,
            "snapshot_sha256": seal.snapshot_sha256,
            "dataset_version_id": str(seal.dataset_version_id),
        }
    )
    return sealed


async def _dry_run_request(db, request: Request, run, body: JobRequest) -> JobRequest:
    """A dry run or an agent trial: no seal is needed yet. The engine's spec stays; the card,
    snapshot and dataset version are the ones the accepted dataset stage fixed in the run's case."""
    dataset = load(run).dataset
    card = (
        await sealed_artifact(
            db, request.app.state, run, DATASET_DATA_CARD, dataset.card_sha256, DataCard
        )
        if dataset is not None
        else None
    )
    if dataset is None or card is None:
        raise APIError(
            409,
            "JOB_NO_DATASET",
            "Accept the dataset stage before experiment design runs its dry run.",
        )
    return body.model_copy(
        update={
            "card": card,
            "snapshot_sha256": dataset.snapshot_sha256,
            "dataset_version_id": dataset.dataset_version_id,
        }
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
    if body.kind in ("dry_run", "agent_trial"):
        # The dataset comes from the case, not from the body: a run without one answers
        # JOB_NO_DATASET.
        sealed = await _dry_run_request(db, request, run, body)
    else:
        if run.dataset_version_id is None or body.dataset_version_id != str(run.dataset_version_id):
            raise APIError(
                409,
                "JOB_DATASET_MISMATCH",
                "The job names a dataset version that is not the run's. "
                "Use the run's dataset version.",
            )
        sealed = (
            body
            if body.kind in ("profile", "count", "explore", "table")
            else await _execute_request(db, request, run, body)
        )
    # The level of disclosure comes from the dataset version, never from the engine's body.
    version = await db.get(DatasetVersion, UUID(sealed.dataset_version_id))
    sealed = sealed.model_copy(update={"disclosure": version.disclosure})
    job = service.add_job(db, stage_run_id=stage.id, engine_key=engine_key, request=sealed)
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


bundle_router = APIRouter(
    prefix=paths.PLATFORM_ENGINE_RUN_BASE,
    tags=["engine jobs"],
    dependencies=[Depends(require_engine_service)],
)


@bundle_router.post(paths.CALLBACK_BUNDLE_SEAL, status_code=201)
async def seal_bundles(
    engine_key: str, stage_run_id: UUID, body: BundleSeal, db=Depends(get_db)
) -> BundleSealed:
    """Seal the digests of the bundles a coding agent wrote, each with its passing calibration.
    Bundles are sealed before the first execute job of the stage run and never change."""
    stage = await db.scalar(
        select(StageRun).where(StageRun.id == stage_run_id, StageRun.engine_key == engine_key)
    )
    if stage is None:
        raise APIError(404, "NOT_FOUND", "Stage run was not found")
    if stage.status in CLOSED_STAGE_STATUSES:
        raise APIError(409, "STAGE_CLOSED", "Stage run is closed")
    seal = await db.scalar(
        select(ResearchSeal)
        .where(ResearchSeal.research_run_id == stage.research_run_id)
        .order_by(ResearchSeal.created_at.desc())
        .limit(1)
    )
    if seal is None:
        raise APIError(
            409,
            "BUNDLE_NO_SEAL",
            "The run has no plan seal. Accept the experiment design stage before sealing bundles.",
        )
    started = await db.scalar(
        select(RunnerJob.id)
        .where(RunnerJob.stage_run_id == stage.id, RunnerJob.kind == "execute")
        .limit(1)
    )
    if started is not None:
        raise APIError(
            409,
            "BUNDLE_AFTER_EXECUTE",
            "An execute job of this stage run already exists. Bundles are sealed before it.",
        )
    passed = {row.experiment_id: row for row in body.calibrations if row.passed}
    failed = [digest.experiment_id for digest in body.bundles if digest.experiment_id not in passed]
    if failed:
        raise APIError(
            422,
            "BUNDLE_CALIBRATION_FAILED",
            f"No passing calibration for {', '.join(failed)}. Seal only bundles that passed.",
        )
    ids = []
    for digest in body.bundles:
        row = await db.scalar(
            select(ResearchBundleSeal).where(
                ResearchBundleSeal.seal_id == seal.id,
                ResearchBundleSeal.experiment_id == digest.experiment_id,
            )
        )
        if row is None:
            row = ResearchBundleSeal(
                seal_id=seal.id,
                stage_run_id=stage.id,
                experiment_id=digest.experiment_id,
                sha256=digest.sha256,
                calibration=passed[digest.experiment_id].model_dump(mode="json"),
            )
            db.add(row)
            await db.flush()
        elif row.sha256 != digest.sha256:
            raise APIError(
                409,
                "BUNDLE_ALREADY_SEALED",
                f"The bundle for {digest.experiment_id} is sealed with another sha256 "
                "and cannot change.",
            )
        ids.append(str(row.id))
    return BundleSealed(bundle_seal_ids=ids)


async def _open_stage(db, engine_key: str, stage_run_id: UUID):
    stage = await db.scalar(
        select(StageRun).where(StageRun.id == stage_run_id, StageRun.engine_key == engine_key)
    )
    if stage is None:
        raise APIError(404, "NOT_FOUND", "Stage run was not found")
    if stage.status in CLOSED_STAGE_STATUSES:
        raise APIError(409, "STAGE_CLOSED", "Stage run is closed")
    return stage


@bundle_router.post(paths.CALLBACK_ENVELOPE)
async def post_envelope(
    engine_key: str, stage_run_id: UUID, body: EnvelopeEntry, request: Request, db=Depends(get_db)
) -> EnvelopeReceipt:
    """Hold one program result in the envelope. The same result again returns the same receipt."""
    stage = await _open_stage(db, engine_key, stage_run_id)
    run = await envelope.lock_run(db, stage)
    return await envelope.post_entry(db, request.app.state, run, body)


@bundle_router.post(paths.CALLBACK_UNSEAL)
async def unseal_envelope(
    engine_key: str, stage_run_id: UUID, body: UnsealRequest, request: Request, db=Depends(get_db)
) -> UnsealResult:
    """Release every result of a lock at once. A second unseal returns the first answer."""
    stage = await _open_stage(db, engine_key, stage_run_id)
    run = await envelope.lock_run(db, stage)
    return await envelope.unseal(db, request.app.state, run, body)
