from datetime import UTC, datetime
from typing import Any
from uuid import UUID, uuid4

from sqlalchemy import JSON, DateTime, ForeignKey, String, UniqueConstraint, Uuid
from sqlalchemy.orm import Mapped, mapped_column

from management.db.base import Base


class EnvelopeEntryRow(Base):
    """One program result an engine posted for a lock. Held until the lock is unsealed; no route
    reads it before. Never changed once written."""

    __tablename__ = "research_envelope_entries"
    __table_args__ = (
        UniqueConstraint(
            "research_run_id", "lock_id", "entry_id", name="uq_research_envelope_entry"
        ),
    )

    id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    research_run_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("research_runs.id", ondelete="CASCADE"), nullable=False
    )
    lock_id: Mapped[str] = mapped_column(String(200), nullable=False)
    entry_id: Mapped[str] = mapped_column(String(200), nullable=False)
    spec_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    kind: Mapped[str] = mapped_column(String(16), nullable=False)
    job_id: Mapped[str] = mapped_column(String(200), nullable=False)
    finished_at: Mapped[str] = mapped_column(String(40), nullable=False)
    result: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False)
    result_sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    received_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=lambda: datetime.now(UTC)
    )


class EnvelopeUnseal(Base):
    """The moment a lock's results were released. One row per lock; a second unseal reads it."""

    __tablename__ = "research_envelope_unseals"
    __table_args__ = (
        UniqueConstraint("research_run_id", "lock_id", name="uq_research_unseal_lock"),
    )

    id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    research_run_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("research_runs.id", ondelete="CASCADE"), nullable=False
    )
    lock_id: Mapped[str] = mapped_column(String(200), nullable=False)
    unsealed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    last_confirmatory_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    approved_by: Mapped[str] = mapped_column(String(8), nullable=False)
