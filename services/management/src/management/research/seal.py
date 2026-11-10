"""The seal: what a run fixed before any confirmatory number was computed.

A seal is written when the experiment design stage is accepted, from the published plan, the
experiment index, the case and the case's dataset block. It is confirmatory until a confirmatory
seal on the same logical dataset has a finished `execute` job: the confirmation rows are used up
by the first analysis that was allowed to look at them.
"""

from datetime import UTC, datetime
from uuid import UUID

from logos_contract import Seal
from logos_contract.artifacts import (
    DATASET_DATA_CARD,
    EXPERIMENT_DESIGN_EXPERIMENT_INDEX,
    DataCard,
)
from sqlalchemy import select

from management.core.errors import APIError
from management.datasets.models import DatasetVersion
from management.research.case import load
from management.research.jobs.models import ResearchSeal, RunnerJob
from management.research.models import RunArtifact


async def latest_artifact(db, stage_run, schema_id: str) -> RunArtifact | None:
    return await db.scalar(
        select(RunArtifact)
        .where(RunArtifact.stage_run_id == stage_run.id, RunArtifact.schema_id == schema_id)
        .order_by(RunArtifact.version.desc())
        .limit(1)
    )


async def sealed_artifact(db, app_state, run, schema_id: str, sha256: str, model):
    """The run's artifact of `schema_id` with this digest, parsed as `model`. None when the run
    has no such artifact or its stored bytes do not parse."""
    artifact = await db.scalar(
        select(RunArtifact)
        .where(
            RunArtifact.run_id == run.id,
            RunArtifact.schema_id == schema_id,
            RunArtifact.sha256 == sha256,
        )
        .limit(1)
    )
    if artifact is None:
        return None
    body = b"".join([chunk async for chunk in app_state.file_store.open(artifact.storage_key)])
    try:
        return model.model_validate_json(body)
    except ValueError:  # pydantic's ValidationError is a ValueError
        return None


async def card_split_digest(app_state, card: RunArtifact) -> str | None:
    """The split mask digest the data card records, or None when the card has no split."""
    body = b"".join([chunk async for chunk in app_state.file_store.open(card.storage_key)])
    try:
        parsed = DataCard.model_validate_json(body)
    except ValueError:  # pydantic's ValidationError is a ValueError
        raise APIError(
            409,
            "DATA_CARD_UNREADABLE",
            "The accepted data card cannot be read. Redo the dataset stage, then accept it.",
        ) from None
    return parsed.split.mask_sha256 if parsed.split is not None else None


async def data_card(db, stage_run) -> RunArtifact | None:
    """The data card a dataset stage published. None when the engine published none: the case
    then gets no dataset block, so no seal is written and no job can name one."""
    return await latest_artifact(db, stage_run, DATASET_DATA_CARD)


async def _split_digest(db, app_state, run, card_sha256: str) -> str | None:
    card = await db.scalar(
        select(RunArtifact)
        .where(
            RunArtifact.run_id == run.id,
            RunArtifact.schema_id == DATASET_DATA_CARD,
            RunArtifact.sha256 == card_sha256,
        )
        .limit(1)
    )
    return await card_split_digest(app_state, card) if card is not None else None


async def _consumed(db, dataset_id: UUID) -> bool:
    """True when a confirmatory seal on this logical dataset has a finished, done execute job.
    A replay job is not counted: it reads the data again but spends nothing."""
    confirmatory = {
        str(seal_id)
        for seal_id in await db.scalars(
            select(ResearchSeal.id)
            .join(DatasetVersion, DatasetVersion.id == ResearchSeal.dataset_version_id)
            .where(DatasetVersion.dataset_id == dataset_id, ResearchSeal.confirmatory.is_(True))
        )
    }
    if not confirmatory:
        return False
    jobs = await db.scalars(
        select(RunnerJob)
        .join(DatasetVersion, DatasetVersion.id == RunnerJob.dataset_version_id)
        .where(
            DatasetVersion.dataset_id == dataset_id,
            RunnerJob.kind == "execute",
            RunnerJob.state == "finished",
            RunnerJob.replay_of_job_id.is_(None),
        )
    )
    return any(
        (job.result or {}).get("status") == "done" and job.request.get("seal_id") in confirmatory
        for job in jobs
    )


async def write_seal(db, app_state, run, stage_run, plan: RunArtifact) -> ResearchSeal | None:
    """Seal the plan a run just accepted. None when the run has no dataset block or the stage
    published no experiment index (the stage is not an experiment design)."""
    case = load(run)
    index = await latest_artifact(db, stage_run, EXPERIMENT_DESIGN_EXPERIMENT_INDEX)
    if case.dataset is None or index is None:
        return None
    version = await db.get(DatasetVersion, UUID(case.dataset.dataset_version_id))
    seal = ResearchSeal(
        research_run_id=run.id,
        stage_key=stage_run.stage_key,
        plan_sha256=plan.sha256,
        spec_sha256=index.sha256,
        case_version=case.version,
        dataset_version_id=version.id,
        snapshot_sha256=case.dataset.snapshot_sha256,
        card_sha256=case.dataset.card_sha256,
        split_mask_sha256=await _split_digest(db, app_state, run, case.dataset.card_sha256),
        confirmatory=not await _consumed(db, version.dataset_id),
    )
    db.add(seal)
    await db.flush()
    return seal


def to_contract(row: ResearchSeal) -> Seal:
    return Seal(
        seal_id=str(row.id),
        research_run_id=str(row.research_run_id),
        plan_sha256=row.plan_sha256,
        spec_sha256=row.spec_sha256,
        case_version=row.case_version,
        dataset_version_id=str(row.dataset_version_id),
        snapshot_sha256=row.snapshot_sha256,
        card_sha256=row.card_sha256,
        split_mask_sha256=row.split_mask_sha256,
        confirmatory=row.confirmatory,
        created_at=row.created_at.astimezone(UTC) if row.created_at else datetime.now(UTC),
    )


async def latest_seal(db, run) -> ResearchSeal | None:
    return await db.scalar(
        select(ResearchSeal)
        .where(ResearchSeal.research_run_id == run.id)
        .order_by(ResearchSeal.created_at.desc())
        .limit(1)
    )


async def seal_of_run(db, run, seal_id: str) -> ResearchSeal | None:
    try:
        key = UUID(seal_id)
    except ValueError:
        return None
    row = await db.get(ResearchSeal, key)
    return row if row is not None and row.research_run_id == run.id else None
