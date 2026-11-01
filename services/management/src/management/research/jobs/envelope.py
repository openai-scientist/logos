"""The sealed envelope: program results the Platform holds for a lock until the engine unseals.

The engine posts each confirmatory and robustness result here. Nothing reads an entry back before
the unseal, which releases every entry of the lock at once.
"""

from datetime import UTC, datetime

from logos_contract import (
    EXPERIMENT_DESIGN_EXP_PLAN,
    EnvelopeEntry,
    EnvelopeReceipt,
    UnsealRequest,
    UnsealResult,
)
from logos_contract.handoff import HANDOFF_SCHEMAS, Lock
from sqlalchemy import select

from management.core.errors import APIError
from management.research.jobs.envelope_models import EnvelopeEntryRow, EnvelopeUnseal
from management.research.models import ResearchRun, StageRun
from management.research.seal import latest_artifact

TIME_FORMAT = "%Y-%m-%dT%H:%M:%S.%fZ"
LOCK_SCHEMA = HANDOFF_SCHEMAS[Lock]
DESIGN_ENGINE_KEY = EXPERIMENT_DESIGN_EXP_PLAN.split(".")[0]


def _utc(moment: datetime) -> datetime:
    """The stored time as UTC; SQLite returns it without a zone."""
    return moment.replace(tzinfo=UTC) if moment.tzinfo is None else moment.astimezone(UTC)


def _text(moment: datetime) -> str:
    return _utc(moment).strftime(TIME_FORMAT)


async def lock_run(db, stage: StageRun) -> ResearchRun:
    """The stage run's research run, locked so posts and the unseal of one run take turns."""
    return await db.scalar(
        select(ResearchRun).where(ResearchRun.id == stage.research_run_id).with_for_update()
    )


async def _check_lock(db, app_state, run: ResearchRun, lock_id: str, spec_hash: str) -> None:
    """The lock is the Lock artifact of the run's newest accepted experiment design stage run."""
    design = await db.scalar(
        select(StageRun)
        .where(
            StageRun.research_run_id == run.id,
            StageRun.engine_key == DESIGN_ENGINE_KEY,
            StageRun.status == "ACCEPTED",
        )
        .order_by(StageRun.iteration.desc(), StageRun.created_at.desc())
        .limit(1)
    )
    artifact = await latest_artifact(db, design, LOCK_SCHEMA) if design is not None else None
    lock = None
    if artifact is not None:
        body = b"".join([chunk async for chunk in app_state.file_store.open(artifact.storage_key)])
        try:
            lock = Lock.model_validate_json(body)
        except ValueError:  # pydantic's ValidationError is a ValueError
            lock = None
    if lock is None or lock.id != lock_id or lock.spec_hash != spec_hash:
        raise APIError(
            409,
            "LOCK_UNKNOWN",
            "No accepted experiment design of this run has a lock with this id and spec hash. "
            "Lock the plan and accept the experiment design stage, then send the lock's own "
            "id and spec_hash.",
        )


def _entry_of(row: EnvelopeEntryRow) -> EnvelopeEntry:
    return EnvelopeEntry(
        lock_id=row.lock_id,
        spec_hash=row.spec_hash,
        entry_id=row.entry_id,
        kind=row.kind,  # type: ignore[arg-type]  # stored from a validated Literal
        job_id=row.job_id,
        finished_at=row.finished_at,
        result=row.result,
        result_sha256=row.result_sha256,
    )


async def _unsealed(db, run: ResearchRun, lock_id: str) -> EnvelopeUnseal | None:
    return await db.scalar(
        select(EnvelopeUnseal).where(
            EnvelopeUnseal.research_run_id == run.id, EnvelopeUnseal.lock_id == lock_id
        )
    )


async def _rows(db, run: ResearchRun, lock_id: str) -> list[EnvelopeEntryRow]:
    return list(
        await db.scalars(
            select(EnvelopeEntryRow)
            .where(EnvelopeEntryRow.research_run_id == run.id, EnvelopeEntryRow.lock_id == lock_id)
            .order_by(EnvelopeEntryRow.received_at, EnvelopeEntryRow.entry_id)
        )
    )


async def post_entry(db, app_state, run: ResearchRun, body: EnvelopeEntry) -> EnvelopeReceipt:
    await _check_lock(db, app_state, run, body.lock_id, body.spec_hash)
    existing = await db.scalar(
        select(EnvelopeEntryRow).where(
            EnvelopeEntryRow.research_run_id == run.id,
            EnvelopeEntryRow.lock_id == body.lock_id,
            EnvelopeEntryRow.entry_id == body.entry_id,
        )
    )
    if existing is not None:
        if existing.result_sha256 != body.result_sha256:
            raise APIError(
                409,
                "ENVELOPE_ENTRY_CONFLICT",
                f"The envelope already holds a different result for {body.entry_id}. "
                "A posted result never changes; do not post it again with other content.",
            )
        return EnvelopeReceipt(entry_id=existing.entry_id, received_at=_text(existing.received_at))
    if await _unsealed(db, run, body.lock_id) is not None:
        raise APIError(
            409,
            "ENVELOPE_CLOSED",
            "The results of this lock were already unsealed. "
            "Post no new result; work from the released results.",
        )
    row = EnvelopeEntryRow(
        research_run_id=run.id,
        lock_id=body.lock_id,
        entry_id=body.entry_id,
        spec_hash=body.spec_hash,
        kind=body.kind,
        job_id=body.job_id,
        finished_at=body.finished_at,
        result=body.result,
        result_sha256=body.result_sha256,
        received_at=datetime.now(UTC),
    )
    db.add(row)
    await db.flush()
    return EnvelopeReceipt(entry_id=row.entry_id, received_at=_text(row.received_at))


def _released(unseal: EnvelopeUnseal, rows: list[EnvelopeEntryRow]) -> UnsealResult:
    return UnsealResult(
        lock_id=unseal.lock_id,
        unsealed_at=_text(unseal.unsealed_at),
        last_confirmatory_at=_text(unseal.last_confirmatory_at),
        approved_by=unseal.approved_by,  # type: ignore[arg-type]  # stored from a validated Literal
        entries=[_entry_of(row) for row in rows],
    )


async def unseal(db, app_state, run: ResearchRun, body: UnsealRequest) -> UnsealResult:
    await _check_lock(db, app_state, run, body.lock_id, body.spec_hash)
    rows = await _rows(db, run, body.lock_id)
    done = await _unsealed(db, run, body.lock_id)
    if done is not None:
        return _released(done, rows)
    if body.approved_by == "user":
        raise APIError(
            409,
            "UNSEAL_APPROVAL_UNSUPPORTED",
            "The Platform records no researcher answer for an unseal yet. "
            "Request the unseal with approved_by auto.",
        )
    held = {row.entry_id for row in rows}
    asked = set(body.entry_ids)
    if absent := sorted(asked - held):
        raise APIError(
            409,
            "ENTRIES_MISSING",
            "The envelope has no result for: " + ", ".join(absent) + ". "
            "Post every result, then ask again.",
        )
    if left_out := sorted(held - asked):
        raise APIError(
            409,
            "ENTRIES_LEFT_OUT",
            "The envelope holds results the request does not name: " + ", ".join(left_out) + ". "
            "Every result of the lock is released at once; name all of them.",
        )
    confirmatory = [row for row in rows if row.kind == "confirmatory"]
    if not confirmatory:
        raise APIError(
            409,
            "ENTRIES_MISSING",
            "The envelope has no confirmatory result. Post the confirmatory results, "
            "then ask again.",
        )
    last = max(_utc(row.received_at) for row in confirmatory)
    now = datetime.now(UTC)
    if now <= last:
        raise APIError(
            409,
            "UNSEAL_TOO_EARLY",
            "The unseal request is not later than the last confirmatory result. Ask again.",
        )
    record = EnvelopeUnseal(
        research_run_id=run.id,
        lock_id=body.lock_id,
        unsealed_at=now,
        last_confirmatory_at=last,
        approved_by=body.approved_by,
    )
    db.add(record)
    await db.flush()
    return _released(record, rows)
