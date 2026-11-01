from datetime import UTC, datetime
from typing import Any
from uuid import UUID, uuid4

from sqlalchemy import (
    JSON,
    Boolean,
    CheckConstraint,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    String,
    UniqueConstraint,
    Uuid,
)
from sqlalchemy.orm import Mapped, mapped_column

from management.db.base import Base
from management.research.jobs import envelope_models  # noqa: F401  # registers the envelope tables


class RunnerJob(Base):
    """One piece of analysis work an engine asked for and the runner picks up.

    The request and the result are contract models stored as JSON. A job is finished once.
    """

    __tablename__ = "runner_jobs"
    __table_args__ = (
        CheckConstraint("state IN ('queued', 'running', 'finished')", name="ck_runner_jobs_state"),
        Index("ix_runner_jobs_state_created", "state", "created_at"),
        Index("ix_runner_jobs_stage_run", "stage_run_id"),
        Index("ix_runner_jobs_replay_of", "replay_of_job_id"),
    )

    id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    stage_run_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("stage_runs.id", ondelete="RESTRICT"), nullable=False
    )
    engine_key: Mapped[str] = mapped_column(String(100), nullable=False)
    dataset_version_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("dataset_versions.id", ondelete="RESTRICT"), nullable=False
    )
    kind: Mapped[str] = mapped_column(String(32), nullable=False)
    request: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False)
    state: Mapped[str] = mapped_column(String(16), nullable=False, default="queued")
    attempts: Mapped[int] = mapped_column(Integer, nullable=False, default=0, server_default="0")
    claimed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    replay_of_job_id: Mapped[UUID | None] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("runner_jobs.id", ondelete="RESTRICT")
    )
    result: Mapped[dict[str, Any] | None] = mapped_column(JSON)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=lambda: datetime.now(UTC)
    )


class ResearchSeal(Base):
    """What a run fixed before any confirmatory number was computed: the plan, the analysis spec,
    the case and the exact data snapshot. Never changed once written."""

    __tablename__ = "research_seals"
    __table_args__ = (Index("ix_research_seals_run", "research_run_id", "created_at"),)

    id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    research_run_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("research_runs.id", ondelete="RESTRICT"), nullable=False
    )
    stage_key: Mapped[str] = mapped_column(String(100), nullable=False)
    plan_sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    spec_sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    case_version: Mapped[int] = mapped_column(Integer, nullable=False)
    dataset_version_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("dataset_versions.id", ondelete="RESTRICT"), nullable=False
    )
    snapshot_sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    card_sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    split_mask_sha256: Mapped[str | None] = mapped_column(String(64))
    confirmatory: Mapped[bool] = mapped_column(Boolean, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=lambda: datetime.now(UTC)
    )


class ResearchBundleSeal(Base):
    """The digest of the code a coding agent wrote for one experiment, sealed with its passing
    calibration before any execute job of the stage run. Never changed once written."""

    __tablename__ = "research_bundle_seals"
    __table_args__ = (
        UniqueConstraint("seal_id", "experiment_id", name="uq_research_bundle_seals_experiment"),
    )

    id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    seal_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("research_seals.id", ondelete="RESTRICT"), nullable=False
    )
    stage_run_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("stage_runs.id", ondelete="RESTRICT"), nullable=False
    )
    experiment_id: Mapped[str] = mapped_column(String(100), nullable=False)
    sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    calibration: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=lambda: datetime.now(UTC)
    )
