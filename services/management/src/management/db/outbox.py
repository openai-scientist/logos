"""The domain outbox: an event joins the transaction of the change it reports.

`emit` adds the row to the caller's session, so a rollback leaves no event and a commit leaves
the change and its event together. An event holds ids and states only, never user text. Readers
take events in `seq` order after the last one they acknowledged (at least once); each keeps its
place in `domain_event_cursors`, and the gap between the newest event and that place is its lag.
"""

from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import UUID, uuid4

from sqlalchemy import JSON, BigInteger, DateTime, Integer, String, Uuid, event, func, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import Mapped, mapped_column

from management.db.base import Base


class DomainEvent(Base):
    __tablename__ = "domain_events"

    seq: Mapped[int] = mapped_column(
        BigInteger().with_variant(Integer, "sqlite"), primary_key=True, autoincrement=True
    )
    event_id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), unique=True, default=uuid4)
    type: Mapped[str] = mapped_column(String(80), nullable=False, index=True)
    aggregate_type: Mapped[str] = mapped_column(String(60), nullable=False)
    aggregate_id: Mapped[str] = mapped_column(String(64), nullable=False)
    project_id: Mapped[UUID | None] = mapped_column(Uuid(as_uuid=True), index=True)
    payload: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    occurred_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(UTC)
    )


class DomainEventCursor(Base):
    """How far one reader has taken the outbox."""

    __tablename__ = "domain_event_cursors"

    consumer: Mapped[str] = mapped_column(String(60), primary_key=True)
    last_seq: Mapped[int] = mapped_column(BigInteger, nullable=False, default=0)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(UTC)
    )


def emit(
    db: AsyncSession,
    type: str,
    aggregate_type: str,
    aggregate_id: Any,
    *,
    project_id: UUID | None = None,
    **payload: Any,
) -> None:
    """Record an event in the caller's transaction. Payload values are ids and states."""
    db.add(
        DomainEvent(
            type=type,
            aggregate_type=aggregate_type,
            aggregate_id=str(aggregate_id),
            project_id=project_id,
            payload={k: str(v) if isinstance(v, UUID) else v for k, v in payload.items()},
        )
    )


#: How long a reader waits at a gap in `seq` before taking it for a rolled-back transaction.
GAP_WAIT = timedelta(minutes=2)


async def read_after(db: AsyncSession, after: int, limit: int = 100) -> list[DomainEvent]:
    """The events after `after`, in order, up to the first young gap. A sequence number is taken
    at insert, not at commit, so a later event can be visible before an earlier one commits;
    reading past that gap would skip the earlier event for good."""
    rows = list(
        await db.scalars(
            select(DomainEvent)
            .where(DomainEvent.seq > after)
            .order_by(DomainEvent.seq)
            .limit(limit)
        )
    )
    settled = datetime.now(UTC) - GAP_WAIT
    taken, expected = [], after + 1
    for row in rows:
        occurred = row.occurred_at
        if occurred.tzinfo is None:
            occurred = occurred.replace(tzinfo=UTC)
        if row.seq != expected and occurred > settled:
            break
        taken.append(row)
        expected = row.seq + 1
    return taken


async def newest_seq(db: AsyncSession) -> int:
    return int(await db.scalar(select(func.max(DomainEvent.seq))) or 0)


REFUSE_CHANGE_SQL = """
CREATE OR REPLACE FUNCTION domain_events_refuse_change() RETURNS trigger AS $$
BEGIN
    RAISE EXCEPTION 'domain events are only added' USING ERRCODE = 'insufficient_privilege';
END;
$$ LANGUAGE plpgsql
"""
APPEND_ONLY_TRIGGER = (
    "CREATE TRIGGER domain_events_append_only BEFORE UPDATE OR DELETE ON domain_events "
    "FOR EACH ROW EXECUTE FUNCTION domain_events_refuse_change()"
)


@event.listens_for(Base.metadata, "after_create")
def _append_only(target, connection, tables=(), **_kw) -> None:
    """Install the guard where tables are created without migrations (Postgres tests)."""
    if connection.dialect.name != "postgresql" or "domain_events" not in {t.name for t in tables}:
        return
    connection.exec_driver_sql(REFUSE_CHANGE_SQL)
    connection.exec_driver_sql(APPEND_ONLY_TRIGGER)
