from datetime import UTC, datetime
from typing import Any
from uuid import UUID, uuid4

from sqlalchemy import (
    JSON,
    BigInteger,
    DateTime,
    ForeignKey,
    Index,
    String,
    Text,
    Uuid,
    event,
    text,
)
from sqlalchemy.orm import Mapped, mapped_column

from management.db.base import Base

# One chain per tenant. The platform has one tenant until tenants exist, so one chain.
DEFAULT_CHAIN = "platform"


class AuditEvent(Base):
    """Who did what, on which object, when, under which policy. Written once, never changed.

    Rows are chained when their transaction commits: ``seq`` is the place in the chain,
    ``prev_hash`` the hash of the row before and ``row_hash`` the hash of this row. The hash
    covers ``details_sha256``, not ``details``, so details can be redacted (set to ``{}``) when
    a project is deleted while the chain still proves the row was there and unchanged.
    Rows written before the chain existed have no ``seq``; they cannot be proven.
    """

    __tablename__ = "audit_events"
    __table_args__ = (
        Index("ix_audit_project_created", "project_id", "created_at"),
        Index("ix_audit_created_id", "created_at", "id"),
        Index("ix_audit_action_created_id", "action", "created_at", "id"),
        Index("uq_audit_chain_seq", "chain", "seq", unique=True),
        Index("uq_audit_source_event", "source_event_id", unique=True),
    )

    id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    actor_user_id: Mapped[UUID | None] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("users.id", ondelete="SET NULL")
    )
    action: Mapped[str] = mapped_column(String(100), nullable=False)
    resource_type: Mapped[str] = mapped_column(String(80), nullable=False)
    resource_id: Mapped[str] = mapped_column(String(64), nullable=False)
    project_id: Mapped[UUID | None] = mapped_column(Uuid(as_uuid=True))
    request_id: Mapped[str | None] = mapped_column(String(64))
    details: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(UTC)
    )
    # user, service, support or system: who acted, whatever account the request carried.
    actor_kind: Mapped[str] = mapped_column(String(20), nullable=False, default="user")
    on_behalf_of_user_id: Mapped[UUID | None] = mapped_column(Uuid(as_uuid=True))
    # allowed, denied or failed; a denial also names the common error code.
    outcome: Mapped[str] = mapped_column(String(20), nullable=False, default="allowed")
    error_code: Mapped[str | None] = mapped_column(String(64))
    command_id: Mapped[str | None] = mapped_column(String(64))
    # The event this row records, so that a repeated event adds no second row.
    source_event_id: Mapped[str | None] = mapped_column(String(120))
    policy_version: Mapped[str | None] = mapped_column(String(64))
    chain: Mapped[str | None] = mapped_column(String(64))
    seq: Mapped[int | None] = mapped_column(BigInteger)
    prev_hash: Mapped[str | None] = mapped_column(String(64))
    row_hash: Mapped[str | None] = mapped_column(String(64))
    details_sha256: Mapped[str | None] = mapped_column(String(64))


class AuditChainHead(Base):
    """The last row of one audit chain. Locked while a transaction appends to the chain."""

    __tablename__ = "audit_chain_heads"

    chain: Mapped[str] = mapped_column(String(64), primary_key=True)
    seq: Mapped[int] = mapped_column(BigInteger, nullable=False, default=0)
    row_hash: Mapped[str | None] = mapped_column(String(64))


class AuditCheckpoint(Base):
    """A sealed block of one chain: rows ``seq_from`` to ``seq_to``.

    ``checkpoint_hash`` links the block to the checkpoint before it. ``signature`` is an HMAC
    with a key the database does not hold, so whoever can write the database cannot forge it.
    """

    __tablename__ = "audit_checkpoints"
    __table_args__ = (Index("uq_audit_checkpoint_end", "chain", "seq_to", unique=True),)

    id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    chain: Mapped[str] = mapped_column(String(64), nullable=False)
    seq_from: Mapped[int] = mapped_column(BigInteger, nullable=False)
    seq_to: Mapped[int] = mapped_column(BigInteger, nullable=False)
    block_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    prev_checkpoint_hash: Mapped[str | None] = mapped_column(String(64))
    checkpoint_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    signature: Mapped[str | None] = mapped_column(String(64))
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=lambda: datetime.now(UTC)
    )


class Incident(Base):
    """Something an operator must look at, such as an audit range that cannot be proven.

    At most one incident of a kind and subject is open at a time.
    """

    __tablename__ = "incidents"
    __table_args__ = (
        Index(
            "uq_incidents_open",
            "kind",
            "subject",
            unique=True,
            postgresql_where=text("status = 'open'"),
            sqlite_where=text("status = 'open'"),
        ),
    )

    id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    kind: Mapped[str] = mapped_column(String(60), nullable=False)
    subject: Mapped[str] = mapped_column(String(120), nullable=False)
    status: Mapped[str] = mapped_column(String(20), nullable=False, default="open")
    summary: Mapped[str] = mapped_column(Text, nullable=False)
    details: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    opened_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=lambda: datetime.now(UTC)
    )
    resolved_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


# The database refuses to change audit evidence. The only allowed updates are the redaction of
# details (to `{}`), which leaves the chained hash intact (details are hashed apart), and the
# actor link set to NULL by the foreign key when a user row goes. The Platform never deletes a
# user row (a deleted account is anonymised), so that happens only by hand, and the chain check
# then reports the row: the actor is part of its hash. Checkpoints are never changed or deleted.
APPEND_ONLY_SQL = """
CREATE OR REPLACE FUNCTION audit_refuse_change() RETURNS trigger AS $$
BEGIN
    IF TG_OP = 'DELETE' THEN
        RAISE EXCEPTION 'audit evidence is never deleted' USING ERRCODE = 'insufficient_privilege';
    END IF;
    IF TG_TABLE_NAME <> 'audit_events' THEN
        RAISE EXCEPTION 'audit evidence is never changed' USING ERRCODE = 'insufficient_privilege';
    END IF;
    IF (to_jsonb(NEW) - 'details' - 'actor_user_id')
           = (to_jsonb(OLD) - 'details' - 'actor_user_id')
       AND (NEW.details::jsonb = OLD.details::jsonb OR NEW.details::jsonb = '{}'::jsonb)
       AND (NEW.actor_user_id IS NOT DISTINCT FROM OLD.actor_user_id OR NEW.actor_user_id IS NULL)
    THEN
        RETURN NEW;
    END IF;
    RAISE EXCEPTION 'audit evidence is never changed' USING ERRCODE = 'insufficient_privilege';
END;
$$ LANGUAGE plpgsql;
"""
APPEND_ONLY_TRIGGERS = (
    "CREATE TRIGGER audit_events_append_only BEFORE UPDATE OR DELETE ON audit_events "
    "FOR EACH ROW EXECUTE FUNCTION audit_refuse_change()",
    "CREATE TRIGGER audit_checkpoints_append_only BEFORE UPDATE OR DELETE ON audit_checkpoints "
    "FOR EACH ROW EXECUTE FUNCTION audit_refuse_change()",
)


@event.listens_for(Base.metadata, "after_create")
def _append_only(target, connection, tables=(), **_kw) -> None:
    """Install the guard where the tables are created without migrations (Postgres tests)."""
    names = {table.name for table in tables}
    if (
        connection.dialect.name != "postgresql"
        or not {"audit_events", "audit_checkpoints"} <= names
    ):
        return
    connection.exec_driver_sql(APPEND_ONLY_SQL)
    for statement in APPEND_ONLY_TRIGGERS:
        connection.exec_driver_sql(statement)
