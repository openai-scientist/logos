"""Database models for indexed project papers."""

from datetime import UTC, datetime
from uuid import UUID, uuid4

from sqlalchemy import (
    JSON,
    CheckConstraint,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    Uuid,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from management.db.base import Base

PAPER_STATUSES = (
    "queued",
    "parsing",
    "embedding",
    "searchable",
    "profiling",
    "ready",
    "failed",
    "deleting",
)


def _now() -> datetime:
    return datetime.now(UTC)


class PaperIndex(Base):
    """Indexing state for a project file, including durable delivery retries."""

    __tablename__ = "paper_index"
    __table_args__ = (
        CheckConstraint(
            "status IN ('queued', 'parsing', 'embedding', 'searchable', "
            "'profiling', 'ready', 'failed', 'deleting')",
            name="ck_paper_index_status",
        ),
        UniqueConstraint("project_file_id", name="uq_paper_index_project_file"),
        Index("ix_paper_index_project", "project_id", "created_at"),
        Index("ix_paper_index_status", "status", "updated_at"),
    )

    id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    project_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("projects.id", ondelete="CASCADE"), nullable=False
    )
    project_file_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("project_files.id", ondelete="CASCADE"), nullable=False
    )
    sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    pipeline_version: Mapped[str | None] = mapped_column(String(128))
    attempts: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    next_run_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    lease_id: Mapped[UUID | None] = mapped_column(Uuid(as_uuid=True))
    status: Mapped[str] = mapped_column(String(16), nullable=False, default="queued")
    progress: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    error: Mapped[str | None] = mapped_column(Text)
    profile_error: Mapped[str | None] = mapped_column(Text)
    chunk_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    title: Mapped[str | None] = mapped_column(String(500))
    name_suggestion: Mapped[dict | None] = mapped_column(JSON)
    doi: Mapped[str | None] = mapped_column(String(255))
    indexed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    created_by_user_id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_now, nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_now, onupdate=_now, nullable=False
    )


class PaperEvidence(Base):
    """A confirmed copy of a citation, independent of the current index."""

    __tablename__ = "paper_evidence"
    __table_args__ = (UniqueConstraint("step_id", "number", name="uq_paper_evidence_step_number"),)

    id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    project_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("projects.id", ondelete="CASCADE"), nullable=False
    )
    step_id: Mapped[UUID | None] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("project_explore_steps.id", ondelete="SET NULL")
    )
    project_file_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("project_files.id", ondelete="RESTRICT"), nullable=False
    )
    number: Mapped[int] = mapped_column(Integer, nullable=False)
    sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    citation: Mapped[dict] = mapped_column(JSON, nullable=False)
    confirmed_by: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), nullable=False)
    confirmed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)


class PaperProfile(Base):
    __tablename__ = "paper_profiles"

    project_file_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("project_files.id", ondelete="CASCADE"), primary_key=True
    )
    sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    profile: Mapped[dict] = mapped_column(
        JSON().with_variant(JSONB(), "postgresql"), nullable=False
    )
    model: Mapped[str] = mapped_column(String(200), nullable=False)
    prompt_version: Mapped[str] = mapped_column(String(32), nullable=False)
    edited_by: Mapped[UUID | None] = mapped_column(Uuid(as_uuid=True))
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_now, onupdate=_now
    )
