"""The seal: what a run fixed before any confirmatory number was computed.

A seal is written when the experiment design stage is accepted, from the published plan, the
experiment index, the case and the case's dataset block.
"""

import logging
from datetime import UTC, datetime
from uuid import UUID, uuid4

from logos_contract import Seal
from logos_contract.artifacts import (
    DATASET_DATA_CARD,
    EXPERIMENT_DESIGN_EXPERIMENT_INDEX,
    DataCard,
)
from sqlalchemy import select

from management.authority.models import AuthorityReceipt
from management.authority.service import digest_of, record_decision
from management.core.errors import APIError
from management.datasets.models import DatasetVersion
from management.research.case import load
from management.research.jobs.models import ResearchSeal
from management.research.models import RunArtifact

logger = logging.getLogger("management.seal")


def seal_digest(row: ResearchSeal) -> str:
    """What the accept that wrote the seal is bound to: every fixed field but the time."""
    return digest_of(to_contract(row).model_dump(mode="json", exclude={"created_at"}))


async def latest_artifact(db, stage_run, schema_id: str) -> RunArtifact | None:
    return await db.scalar(
        select(RunArtifact)
        .where(RunArtifact.stage_run_id == stage_run.id, RunArtifact.schema_id == schema_id)
        .order_by(RunArtifact.version.desc())
        .limit(1)
    )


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


async def run_split_digest(db, app_state, run) -> str | None:
    """The split digest of the data card the run's case names; None before the run has one."""
    case = load(run)
    if case.dataset is None:
        return None
    return await _split_digest(db, app_state, run, case.dataset.card_sha256)


async def seals_on_accept(db, run, stage_run) -> bool:
    """Whether accepting this stage locks the plan: the run has a dataset block and the stage
    published an experiment index."""
    return (
        load(run).dataset is not None
        and await latest_artifact(db, stage_run, EXPERIMENT_DESIGN_EXPERIMENT_INDEX) is not None
    )


async def write_seal(
    db, app_state, run, stage_run, plan: RunArtifact, *, decided_by_user_id
) -> ResearchSeal | None:
    """Seal the plan a run just accepted, with the authority receipt of that accept bound to the
    seal's digest. None when the run has no dataset block or the stage published no experiment
    index (the stage is not an experiment design)."""
    if not await seals_on_accept(db, run, stage_run):
        return None
    case = load(run)
    index = await latest_artifact(db, stage_run, EXPERIMENT_DESIGN_EXPERIMENT_INDEX)
    version = await db.get(DatasetVersion, UUID(case.dataset.dataset_version_id))
    seal = ResearchSeal(
        id=uuid4(),
        created_at=datetime.now(UTC),
        research_run_id=run.id,
        stage_key=stage_run.stage_key,
        plan_sha256=plan.sha256,
        spec_sha256=index.sha256,
        case_version=case.version,
        dataset_version_id=version.id,
        snapshot_sha256=case.dataset.snapshot_sha256,
        card_sha256=case.dataset.card_sha256,
        split_mask_sha256=await _split_digest(db, app_state, run, case.dataset.card_sha256),
        confirmatory=True,
    )
    receipt = await record_decision(
        db,
        project_id=run.project_id,
        decision_ref=f"seal:{seal.id}",
        subject_type="research_seal",
        subject_id=str(seal.id),
        subject_digest=seal_digest(seal),
        decided_by_user_id=decided_by_user_id,
        outcome="approved",
    )
    seal.receipt_id = receipt.id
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
    """The run's newest seal, only when its receipt still matches it. A seal with no receipt or
    with a receipt for other content is not handed on: no later stage can then compute a
    confirmatory result under it."""
    seal = await db.scalar(
        select(ResearchSeal)
        .where(ResearchSeal.research_run_id == run.id)
        .order_by(ResearchSeal.created_at.desc())
        .limit(1)
    )
    if seal is None:
        return None
    receipt = await db.get(AuthorityReceipt, seal.receipt_id) if seal.receipt_id else None
    if receipt is None or receipt.subject_digest != seal_digest(seal):
        logger.warning("seal %s of run %s has no matching receipt", seal.id, run.id)
        return None
    return seal
