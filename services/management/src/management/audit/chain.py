"""The audit chain: each row carries the hash of the row before it.

`record_audit` keeps new rows on the session. When the transaction commits, the rows are
appended to the chain under a lock on the chain head, so the order is fixed and every row's
previous hash is known. A rolled-back transaction leaves no audit row and no gap.

`verify_chain` recomputes the chain and the checkpoints and reports, range by range, what is
proven, what is chained but not yet sealed, what cannot be proven and where it is broken. A
broken or unprovable range opens an incident; no range is ever reported as verified wrongly.
"""

import asyncio
import hashlib
import hmac
import json
import logging
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

from sqlalchemy import event, func, select
from sqlalchemy.orm import Session

from management.audit.models import (
    DEFAULT_CHAIN,
    AuditChainHead,
    AuditCheckpoint,
    AuditEvent,
    Incident,
)

PENDING = "audit_pending"
logger = logging.getLogger("management.audit.chain")


def canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _instant(value: datetime) -> str:
    # SQLite gives naive datetimes back; every stored time is UTC.
    aware = value if value.tzinfo is not None else value.replace(tzinfo=UTC)
    return aware.astimezone(UTC).isoformat(timespec="microseconds")


def _text(value: Any) -> str | None:
    return None if value is None else str(value)


def row_hash(row: AuditEvent) -> str:
    return sha256(
        canonical(
            {
                "chain": row.chain,
                "seq": row.seq,
                "prev_hash": row.prev_hash,
                "id": str(row.id),
                "actor_user_id": _text(row.actor_user_id),
                "actor_kind": row.actor_kind,
                "on_behalf_of_user_id": _text(row.on_behalf_of_user_id),
                "action": row.action,
                "resource_type": row.resource_type,
                "resource_id": row.resource_id,
                "project_id": _text(row.project_id),
                "request_id": row.request_id,
                "outcome": row.outcome,
                "error_code": row.error_code,
                "command_id": row.command_id,
                "source_event_id": row.source_event_id,
                "policy_version": row.policy_version,
                "details_sha256": row.details_sha256,
                "created_at": _instant(row.created_at),
            }
        )
    )


def _head(session: Session, chain: str) -> AuditChainHead:
    # populate_existing: a head already in the session is read again under the lock, or its cached
    # ``seq`` is given out a second time after another writer took it
    query = (
        select(AuditChainHead)
        .where(AuditChainHead.chain == chain)
        .with_for_update()
        .execution_options(populate_existing=True)
    )
    head = session.execute(query).scalar_one_or_none()
    if head is not None:
        return head
    dialect = session.get_bind().dialect.name
    if dialect == "postgresql":
        from sqlalchemy.dialects.postgresql import insert as dialect_insert
    else:
        from sqlalchemy.dialects.sqlite import insert as dialect_insert
    session.execute(
        dialect_insert(AuditChainHead)
        .values(chain=chain, seq=0, row_hash=None)
        .on_conflict_do_nothing(index_elements=["chain"])
    )
    return session.execute(query).scalar_one()


@event.listens_for(Session, "before_commit")
def _append_to_chain(session: Session) -> None:
    pending: list[AuditEvent] = session.info.pop(PENDING, [])
    if not pending:
        return
    head = _head(session, DEFAULT_CHAIN)
    for row in pending:
        row.chain = DEFAULT_CHAIN
        row.seq = head.seq + 1
        row.prev_hash = head.row_hash
        row.row_hash = row_hash(row)
        head.seq, head.row_hash = row.seq, row.row_hash
        session.add(row)
    session.flush()


@event.listens_for(Session, "after_soft_rollback")
def _drop_pending(session: Session, previous_transaction) -> None:
    if previous_transaction.parent is None:
        session.info.pop(PENDING, None)


def queue(session: Session, row: AuditEvent) -> None:
    # The hash covers the id, so it is fixed now rather than by the column default at insert.
    row.id = row.id or uuid4()
    row.details_sha256 = sha256(canonical(row.details or {}))
    session.info.setdefault(PENDING, []).append(row)


# --- checkpoints -------------------------------------------------------------------------------


def _checkpoint_hash(prev: str | None, seq_from: int, seq_to: int, block_hash: str) -> str:
    return sha256(canonical([prev, seq_from, seq_to, block_hash]))


def _sign(key: str | None, digest: str) -> str | None:
    if not key:
        return None
    return hmac.new(key.encode(), digest.encode(), hashlib.sha256).hexdigest()


async def write_checkpoint(db, *, key: str | None, chain: str = DEFAULT_CHAIN) -> bool:
    """Seal the rows appended since the last checkpoint. False when there was nothing new."""
    last = await db.scalar(
        select(AuditCheckpoint)
        .where(AuditCheckpoint.chain == chain)
        .order_by(AuditCheckpoint.seq_to.desc())
        .limit(1)
    )
    head = await db.scalar(
        select(AuditEvent)
        .where(AuditEvent.chain == chain, AuditEvent.seq.is_not(None))
        .order_by(AuditEvent.seq.desc())
        .limit(1)
    )
    seq_from = (last.seq_to if last else 0) + 1
    if head is None or head.seq < seq_from:
        return False
    prev = last.checkpoint_hash if last else None
    digest = _checkpoint_hash(prev, seq_from, head.seq, head.row_hash)
    db.add(
        AuditCheckpoint(
            chain=chain,
            seq_from=seq_from,
            seq_to=head.seq,
            block_hash=head.row_hash,
            prev_checkpoint_hash=prev,
            checkpoint_hash=digest,
            signature=_sign(key, digest),
        )
    )
    await db.commit()
    return True


# --- verification ------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Range:
    # verified: chained and sealed by a valid checkpoint; chained: hashes hold, no checkpoint
    # yet; unproven: no chain covers it; broken: a hash or a checkpoint does not hold.
    state: str
    seq_from: int | None
    seq_to: int | None
    rows: int
    reason: str | None = None


@dataclass(slots=True)
class IntegrityReport:
    chain: str
    checked_at: datetime
    ranges: list[Range] = field(default_factory=list)
    redacted_rows: int = 0

    @property
    def intact(self) -> bool:
        return all(item.state != "broken" for item in self.ranges)


async def verify_chain(db, *, key: str | None, chain: str = DEFAULT_CHAIN) -> IntegrityReport:
    report = IntegrityReport(chain=chain, checked_at=datetime.now(UTC))
    legacy = await db.scalar(
        select(func.count()).select_from(AuditEvent).where(AuditEvent.seq.is_(None))
    )
    if legacy:
        report.ranges.append(
            Range("unproven", None, None, int(legacy), "written before the audit chain existed")
        )

    checkpoints = (
        await db.scalars(
            select(AuditCheckpoint)
            .where(AuditCheckpoint.chain == chain)
            .order_by(AuditCheckpoint.seq_to)
        )
    ).all()
    # Only the hashes a checkpoint seals are kept, not one per row.
    sealed = {checkpoint.seq_to for checkpoint in checkpoints}
    breaks: list[tuple[int, str]] = []
    hashes: dict[int, str] = {}
    expected_seq, prev = 1, None
    rows = await db.stream_scalars(
        select(AuditEvent)
        .where(AuditEvent.chain == chain, AuditEvent.seq.is_not(None))
        .order_by(AuditEvent.seq)
        .execution_options(yield_per=500)
    )
    last_seq = 0
    async for row in rows:
        if row.seq != expected_seq:
            breaks.append((expected_seq, f"rows {expected_seq} to {row.seq - 1} are missing"))
        elif row.prev_hash != prev:
            breaks.append((row.seq, "the link to the row before does not hold"))
        elif row_hash(row) != row.row_hash:
            breaks.append((row.seq, "the row was changed after it was written"))
        if sha256(canonical(row.details or {})) != row.details_sha256:
            if row.details:
                breaks.append((row.seq, "the details were changed after they were written"))
            else:
                report.redacted_rows += 1
        if row.seq in sealed:
            hashes[row.seq] = row.row_hash
        expected_seq, prev, last_seq = row.seq + 1, row.row_hash, row.seq

    sealed_to, prev_checkpoint = 0, None
    for checkpoint in checkpoints:
        reason = None
        if checkpoint.seq_from != sealed_to + 1:
            reason = "a checkpoint is missing before this block"
        elif checkpoint.prev_checkpoint_hash != prev_checkpoint:
            reason = "the checkpoint does not link to the one before"
        elif checkpoint.checkpoint_hash != _checkpoint_hash(
            prev_checkpoint, checkpoint.seq_from, checkpoint.seq_to, checkpoint.block_hash
        ):
            reason = "the checkpoint was changed"
        elif hashes.get(checkpoint.seq_to) != checkpoint.block_hash:
            reason = "the rows no longer match the checkpoint"
        elif key and checkpoint.signature != _sign(key, checkpoint.checkpoint_hash):
            reason = "the checkpoint signature does not hold"
        block_breaks = [b for b in breaks if checkpoint.seq_from <= b[0] <= checkpoint.seq_to]
        if reason is None and block_breaks:
            reason = block_breaks[0][1]
        rows_in_block = checkpoint.seq_to - checkpoint.seq_from + 1
        report.ranges.append(
            Range(
                "broken" if reason else "verified",
                checkpoint.seq_from,
                checkpoint.seq_to,
                rows_in_block,
                reason,
            )
        )
        sealed_to, prev_checkpoint = checkpoint.seq_to, checkpoint.checkpoint_hash

    if last_seq > sealed_to:
        tail = [b for b in breaks if b[0] > sealed_to]
        report.ranges.append(
            Range(
                "broken" if tail else "chained",
                sealed_to + 1,
                last_seq,
                last_seq - sealed_to,
                tail[0][1] if tail else "not sealed by a checkpoint yet",
            )
        )
    return report


async def checkpoint_forever(app_state) -> None:
    """Seal new rows, then check the whole chain; a broken range opens an incident."""
    settings = app_state.settings
    secret = settings.audit_checkpoint_key
    key = secret.get_secret_value() if secret else None
    while True:
        await asyncio.sleep(settings.audit_checkpoint_interval_seconds)
        try:
            async with app_state.session_factory() as db:
                await write_checkpoint(db, key=key)
                await open_incident_if_broken(db, await verify_chain(db, key=key))
        except Exception:  # noqa: BLE001 - the loop must outlive one failed round
            logger.exception("audit checkpoint round failed")


async def open_incident_if_broken(db, report: IntegrityReport) -> None:
    """One open incident per chain while any range is broken."""
    broken = [item for item in report.ranges if item.state == "broken"]
    if not broken:
        return
    subject = f"audit-chain:{report.chain}"
    exists = await db.scalar(
        select(Incident.id).where(
            Incident.kind == "audit_integrity",
            Incident.subject == subject,
            Incident.status == "open",
        )
    )
    if exists is not None:
        return
    db.add(
        Incident(
            kind="audit_integrity",
            subject=subject,
            summary="Part of the audit chain cannot be proven",
            details={
                "ranges": [{"from": b.seq_from, "to": b.seq_to, "reason": b.reason} for b in broken]
            },
        )
    )
    await db.commit()
