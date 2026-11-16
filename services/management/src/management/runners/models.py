from datetime import UTC, datetime
from typing import Any
from uuid import UUID, uuid4

from sqlalchemy import JSON, Boolean, DateTime, ForeignKey, Index, Integer, String, Uuid
from sqlalchemy import false as sa_false
from sqlalchemy.orm import Mapped, mapped_column

from management.db.base import Base


class Runner(Base):
    """A runner on a researcher's own machine, bound to one project.

    It proves who it is with a token that is shown once; only the digest is stored. It reads
    the files of its local datasets in place, so no file or row ever reaches the Platform.
    """

    __tablename__ = "runners"
    __table_args__ = (Index("ix_runners_project", "project_id"),)

    id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    project_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("projects.id", ondelete="RESTRICT"), nullable=False
    )
    name: Mapped[str] = mapped_column(String(160), nullable=False)
    token_digest: Mapped[str] = mapped_column(String(64), unique=True, nullable=False)
    created_by_user_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("users.id", ondelete="RESTRICT"), nullable=False
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=lambda: datetime.now(UTC)
    )
    last_seen_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    capabilities: Mapped[dict[str, Any] | None] = mapped_column(JSON)
    capabilities_updated_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    revoked_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    # Set for signed Local Nodes, including rows connected through the retired code flow.
    public_key: Mapped[str | None] = mapped_column(String(64))
    node_id: Mapped[str | None] = mapped_column(String(64))
    node_version: Mapped[str | None] = mapped_column(String(64))
    # Where the Node's own ledger stood when it paired: its next release chains to this.
    ledger_base_hash: Mapped[str | None] = mapped_column(String(64))
    ledger_base_sequence: Mapped[int | None] = mapped_column(Integer)
    # Set when a signed-in Local Node device connected this project (instead of a pairing code).
    device_id: Mapped[UUID | None] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("node_devices.id", ondelete="RESTRICT")
    )
    # A Researcher's device waits for the Project Manager; jobs and registration need `approved`.
    approval: Mapped[str] = mapped_column(
        String(16), nullable=False, default="approved", server_default="approved"
    )


class RunnerRelease(Base):
    """One aggregate a Local Node released, with the receipt it signed. Rows are only added:
    `sequence` and `previous_hash` chain them per runner, as on the Node's own ledger."""

    __tablename__ = "runner_releases"
    __table_args__ = (
        Index("ix_runner_releases_runner_sequence", "runner_id", "sequence", unique=True),
    )

    id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    runner_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("runners.id", ondelete="RESTRICT"), nullable=False
    )
    job_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("runner_jobs.id", ondelete="RESTRICT"), nullable=False
    )
    release_id: Mapped[str] = mapped_column(String(64), unique=True, nullable=False)
    sequence: Mapped[int] = mapped_column(Integer, nullable=False)
    entry_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    previous_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    dataset_version_id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), nullable=False)
    snapshot_sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    result: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False)
    receipt: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False)
    # The release did not follow the last one the Platform holds for its device: one sent before
    # it was not delivered (its project was disconnected). Kept and reported, never repaired.
    chain_gap: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False, server_default=sa_false()
    )
    received_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=lambda: datetime.now(UTC)
    )
