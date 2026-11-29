"""The seal: what a run fixed before any confirmatory number was computed.

A seal is written when the experiment design stage is accepted, from the published plan, the
experiment index, the case and the case's dataset block.
"""

import json
import logging
from datetime import UTC, datetime
from typing import Any
from uuid import UUID, uuid4

from logos_contract import Seal, SplitKind
from logos_contract.artifacts import (
    DATASET_DATA_CARD,
    EXPERIMENT_DESIGN_EXPERIMENT_INDEX,
    DataCard,
    ExperimentIndex,
)
from logos_contract.handoff import HANDOFF_SCHEMAS, AnalysisPlan
from sqlalchemy import select

from management.authority.models import AuthorityReceipt
from management.authority.service import digest_of, record_decision
from management.core.errors import APIError
from management.datasets.models import DatasetVersion
from management.research import partitions
from management.research.case import load
from management.research.jobs.envelope_models import EnvelopeEntryRow, EnvelopeUnseal
from management.research.jobs.models import ResearchSeal, RunnerJob
from management.research.models import RunArtifact, StageRun

logger = logging.getLogger("management.seal")

#: The stage whose jobs read every row by design (counts and summaries of the table, drawn before
#: the split exists); the jobs of every later stage are checked against the confirmation part.
DATASET_ENGINE = DATASET_DATA_CARD.split(".")[0]
#: The parts a job may read before the lock without reading the confirmation part.
OUTSIDE_CONFIRMATION = ("exploration", "reserve")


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


def reads_confirmation(request: dict[str, Any]) -> bool:
    """Whether a job request read, or cannot be shown not to have read, the confirmation part. It
    fails closed: a request whose rows or parts cannot be told counts as a read. A bundle reads the
    exploration rows only, and the estimate operation reads them whatever it is asked."""
    kind = request.get("kind")
    if kind == "bundle":
        return False
    table = request.get("table")
    if kind != "table" or not isinstance(table, dict):
        return True
    calls = table.get("calls")
    if not isinstance(calls, list) or not calls:
        return True
    for call in calls:
        if not isinstance(call, dict):
            return True
        if call.get("op") == "estimate":
            continue
        rows = (call.get("args") or {}).get("rows")
        parts = rows.get("parts") if isinstance(rows, dict) else None
        if not isinstance(parts, list) or not parts:
            return True  # no rows argument is every row
        if any(part not in OUTSIDE_CONFIRMATION for part in parts):
            return True
    return False


async def plan_chose_every_row(db, app_state, stage_run) -> bool:
    """Whether the analysis plan the stage published records the researcher's choice of every row
    with no confirmation part, on every hypothesis."""
    plan = await latest_artifact(db, stage_run, HANDOFF_SCHEMAS[AnalysisPlan])
    if plan is None:
        return False
    body = b"".join([chunk async for chunk in app_state.file_store.open(plan.storage_key)])
    try:
        hypotheses = json.loads(body).get("hypotheses")
    except (ValueError, AttributeError):
        return False
    if not isinstance(hypotheses, list) or not hypotheses:
        return False
    return all(
        isinstance(h, dict)
        and (h.get("split_choice") or {}).get("kind") == SplitKind.exploratory_all.value
        for h in hypotheses
    )


async def confirmation_touched(db, app_state, run) -> str | None:
    """Why the run can no longer give up its confirmation part, or None: a job read it or cannot be
    shown not to have, the envelope holds a result, or the run has a seal already. A dataset job
    created before the split mask existed cannot have read a part; one created after counts like
    any other, and when the mask time cannot be established every dataset job counts."""
    digest = await run_split_digest(db, app_state, run)
    jobs = (
        await db.execute(
            select(
                RunnerJob.id,
                RunnerJob.request,
                RunnerJob.engine_key,
                RunnerJob.created_at,
                RunnerJob.result,
            )
            .join(StageRun, StageRun.id == RunnerJob.stage_run_id)
            .where(StageRun.research_run_id == run.id)
        )
    ).all()
    # the mask's own time: the earliest dataset job whose stored answer (``result.table``, one
    # answer per call) holds the card's mask digest, which is the job that drew the split. The
    # platform keeps no mask record of its own. With no such job the time is unknown and no
    # dataset job is excused.
    drawn = [
        created_at
        for _, _, engine_key, created_at, result in jobs
        if digest
        and engine_key == DATASET_ENGINE
        and any(
            isinstance(answer, dict) and answer.get("mask_digest") == digest
            for answer in (result or {}).get("table") or []
        )
    ]
    mask_at = min(drawn) if drawn else None
    for job_id, request, engine_key, created_at, _ in jobs:
        if engine_key == DATASET_ENGINE and mask_at is not None and created_at <= mask_at:
            continue
        if reads_confirmation(request if isinstance(request, dict) else {}):
            when = (
                "; the time of the split mask could not be established, so every dataset job counts"
                if engine_key == DATASET_ENGINE and mask_at is None
                else ""
            )
            return (
                f"job {job_id} read, or cannot be shown not to have read, the confirmation "
                f"part{when}"
            )
    held = await db.scalar(
        select(EnvelopeEntryRow.id).where(EnvelopeEntryRow.research_run_id == run.id).limit(1)
    )
    if held is not None:
        return "the envelope already holds a result of this run"
    if await db.scalar(
        select(ResearchSeal.id).where(ResearchSeal.research_run_id == run.id).limit(1)
    ):
        return "the run has a seal already"
    return None


async def seal_confirmatory(db, app_state, run, stage_run) -> bool:
    """Whether the seal about to be written holds a confirmatory part. False when the run already
    unsealed an earlier lock (its confirmation rows were opened, so nothing confirms on them), or
    when the plan records the choice of every row and nothing of the confirmation part was read;
    the accept is refused when the plan records the choice and something was."""
    if not await plan_chose_every_row(db, app_state, stage_run):
        opened = await db.scalar(
            select(EnvelopeUnseal.id).where(EnvelopeUnseal.research_run_id == run.id).limit(1)
        )
        if opened is not None:
            return False
        # the one place a confirmatory seal is decided: not on rows another run already opened
        if spent := await partitions.spent_part(
            db, run, snapshot_sha256=load(run).dataset.snapshot_sha256
        ):
            raise spent.error()
        return True
    if reason := await confirmation_touched(db, app_state, run):
        raise APIError(
            409,
            "SPLIT_CHOICE_TOO_LATE",
            f"The plan gives up its confirmation part, but {reason}. Reopen the lock and keep the "
            "split, or start again from a new version of the file.",
        )
    return False


async def seals_on_accept(db, run, stage_run) -> bool:
    """Whether accepting this stage locks the plan: the run has a dataset block and the stage
    published an experiment index."""
    return (
        load(run).dataset is not None
        and await latest_artifact(db, stage_run, EXPERIMENT_DESIGN_EXPERIMENT_INDEX) is not None
    )


async def plan_explores(db, app_state, stage_run) -> bool:
    """Whether the plan this stage published is an exploration round: it reads the exploration
    rows only and fixes nothing for the confirmation part. A plan with no ``row_mode`` (or any
    other value) is a confirmation plan, so only the word ``explore`` opts out of the lock."""
    plan = await latest_artifact(db, stage_run, HANDOFF_SCHEMAS[AnalysisPlan])
    if plan is None:
        return False
    body = b"".join([chunk async for chunk in app_state.file_store.open(plan.storage_key)])
    try:
        return json.loads(body).get("row_mode") == "explore"
    except (ValueError, AttributeError):
        return False


async def write_seal(
    db, app_state, run, stage_run, plan: RunArtifact, *, decided_by_user_id
) -> ResearchSeal | None:
    """Seal the plan a run just accepted, with the authority receipt of that accept bound to the
    seal's digest. None when the run has no dataset block, when the stage published no experiment
    index (the stage is not an experiment design), or when the plan is an exploration round: no
    confirmatory seal exists before the plan that confirms is locked."""
    if not await seals_on_accept(db, run, stage_run):
        return None
    if await plan_explores(db, app_state, stage_run):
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
        confirmatory=await seal_confirmatory(db, app_state, run, stage_run),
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
    if seal.confirmatory:
        await partitions.append(
            db,
            run,
            part=partitions.CONFIRMATION,
            state="sealed",
            snapshot_sha256=seal.snapshot_sha256,
            rows=seal.split_mask_sha256 or partitions.UNKNOWN_ROWS,
        )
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


async def sealed_outcomes(db, app_state, run) -> list[str]:
    """The outcomes of the run's locked analysis while its results are sealed: those of the
    experiment index the newest confirmatory seal fixed, and none once any lock of the run was
    unsealed. Only the Platform knows this, so a table job is bound to it here."""
    seal = await latest_seal(db, run)
    if seal is None or not seal.confirmatory:
        return []
    if await db.scalar(
        select(EnvelopeUnseal.id).where(EnvelopeUnseal.research_run_id == run.id).limit(1)
    ):
        return []
    index = await db.scalar(
        select(RunArtifact)
        .where(
            RunArtifact.run_id == run.id,
            RunArtifact.schema_id == EXPERIMENT_DESIGN_EXPERIMENT_INDEX,
            RunArtifact.sha256 == seal.spec_sha256,
        )
        .limit(1)
    )
    if index is None:
        return []
    body = b"".join([chunk async for chunk in app_state.file_store.open(index.storage_key)])
    try:
        found = ExperimentIndex.model_validate_json(body)
    except ValueError:  # pydantic's ValidationError is a ValueError
        return []
    return sorted({name for e in found.experiments for name in e.outcome})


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
