from datetime import UTC, datetime
from typing import Any
from uuid import UUID, uuid4

from sqlalchemy import (
    JSON,
    BigInteger,
    Boolean,
    CheckConstraint,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    Uuid,
    text,
)
from sqlalchemy.orm import Mapped, mapped_column

from management.db.base import Base

ACTIVE_RUN_STATUSES = ("queued", "running", "paused", "awaiting_review")
FINISHED_RUN_STATUSES = ("completed", "budget_exceeded", "failed")
_ACTIVE_RUN = text(
    "status IN ('queued', 'running', 'paused', 'awaiting_review') "
    "OR (status = 'budget_exceeded' AND pipeline_key IS NOT NULL)"
)
_PENDING_REVIEW = text("submitted_at IS NULL")


class ResearchContext(Base):
    """Archived research context retained for historical runs; no write API is exposed."""

    __tablename__ = "research_contexts"
    __table_args__ = (
        UniqueConstraint("project_id", "version_number", name="uq_research_contexts_number"),
    )

    id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    project_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("projects.id", ondelete="RESTRICT"), nullable=False
    )
    version_number: Mapped[int] = mapped_column(Integer, nullable=False)
    body: Mapped[str] = mapped_column(Text, nullable=False)
    front_matter: Mapped[dict[str, Any] | None] = mapped_column(JSON)
    created_by_user_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("users.id", ondelete="RESTRICT"), nullable=False
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(UTC)
    )


class ResearchRun(Base):
    """One execution of Popper on a fixed dataset version or research topic."""

    __tablename__ = "research_runs"
    __table_args__ = (
        CheckConstraint(
            "status IN ('queued', 'running', 'paused', 'awaiting_review', 'completed', "
            "'budget_exceeded', 'failed', 'stopped')",
            name="ck_research_runs_status",
        ),
        CheckConstraint(
            "interaction_mode IS NULL OR interaction_mode IN ('auto','light')",
            name="ck_research_runs_interaction_mode",
        ),
        CheckConstraint(
            "charter_status IN ('none','pending','settled','skipped')",
            name="ck_research_runs_charter_status",
        ),
        # A project works on one run at a time.
        Index(
            "uq_research_runs_active_project",
            "project_id",
            unique=True,
            postgresql_where=_ACTIVE_RUN,
            sqlite_where=_ACTIVE_RUN,
        ),
        Index("ix_research_runs_project_created", "project_id", "created_at"),
    )

    id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    project_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("projects.id", ondelete="RESTRICT"), nullable=False
    )
    dataset_version_id: Mapped[UUID | None] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("dataset_versions.id", ondelete="RESTRICT"), nullable=True
    )
    research_context_id: Mapped[UUID | None] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("research_contexts.id", ondelete="RESTRICT"), nullable=True
    )
    created_by_user_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("users.id", ondelete="RESTRICT"), nullable=False
    )
    # The run's research case (`logos_contract.ResearchCase`): the one source of its aim and scope.
    research_case: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False)
    review_mode: Mapped[str | None] = mapped_column(String(20), nullable=True, default="light")
    last_seq: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    last_source_seq: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    pipeline_key: Mapped[str | None] = mapped_column(String(100))
    current_stage_key: Mapped[str | None] = mapped_column(String(100))
    interaction_mode: Mapped[str | None] = mapped_column(String(20))
    iteration: Mapped[int] = mapped_column(Integer, default=1, nullable=False)
    # Whether the AI PI's charter (stored in `research_case`) still awaits a decision.
    charter_status: Mapped[str] = mapped_column(
        String(10), nullable=False, default="none", server_default="none"
    )
    # Known risks carried to the stage that must control them (contract `Obligation`).
    obligations: Mapped[list[dict[str, Any]]] = mapped_column(
        JSON, nullable=False, default=list, server_default="[]"
    )

    status: Mapped[str] = mapped_column(String(20), nullable=False, default="queued")
    auto_review: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    # Tokens (input + output) the run may spend, and what its stage runs and PI consultations used.
    token_budget: Mapped[int] = mapped_column(BigInteger, nullable=False)
    tokens_used: Mapped[int] = mapped_column(BigInteger, nullable=False, default=0)
    failure_message: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(UTC)
    )
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(UTC),
        onupdate=lambda: datetime.now(UTC),
    )

    @property
    def problem_text(self) -> str | None:
        """The research problem, once the case has one."""
        problem = (self.research_case or {}).get("problem")
        return problem["text"] if problem else None


class RunEvent(Base):
    """One immutable event in the stream of a research run."""

    __tablename__ = "run_events"
    __table_args__ = (
        CheckConstraint("seq >= 1", name="ck_run_events_seq"),
        Index("ix_run_events_run_id_seq", "run_id", "seq"),
        Index(
            "run_events_source_seq",
            "stage_run_id",
            "source_seq",
            unique=True,
            postgresql_where=text("source_seq IS NOT NULL"),
            sqlite_where=text("source_seq IS NOT NULL"),
        ),
    )

    run_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("research_runs.id", ondelete="CASCADE"), primary_key=True
    )
    seq: Mapped[int] = mapped_column(Integer, primary_key=True)
    source_seq: Mapped[int | None] = mapped_column(Integer, nullable=True)
    stage_run_id: Mapped[UUID | None] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("stage_runs.id")
    )
    type: Mapped[str] = mapped_column(String(48), nullable=False)
    stage_key: Mapped[str | None] = mapped_column(String(32), nullable=True)
    step_key: Mapped[str | None] = mapped_column(String(100))
    iteration: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    phase: Mapped[str | None] = mapped_column(String(32))
    event_class: Mapped[str] = mapped_column(
        "class", String(20), nullable=False, default="lifecycle"
    )
    summary: Mapped[str | None] = mapped_column(Text)
    refs: Mapped[list[str]] = mapped_column(JSON, nullable=False, default=list)
    actor: Mapped[str | None] = mapped_column(String(32), nullable=True)
    payload: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(UTC), nullable=False
    )


class RunGate(Base):
    """A human-in-the-loop review gate opened during a research run."""

    __tablename__ = "run_gates"
    __table_args__ = (
        Index(
            "uq_run_gates_open",
            "stage_run_id",
            unique=True,
            postgresql_where=text("answer IS NULL"),
            sqlite_where=text("answer IS NULL"),
        ),
    )

    id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    run_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("research_runs.id", ondelete="CASCADE"), nullable=False
    )
    gate_key: Mapped[str] = mapped_column(String(32), nullable=False)
    stage_run_id: Mapped[UUID | None] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("stage_runs.id")
    )
    kind: Mapped[str] = mapped_column(String(32), nullable=False)
    spec: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False)
    opened_seq: Mapped[int] = mapped_column(Integer, nullable=False)
    answer: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    answered_by_user_id: Mapped[UUID | None] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("users.id", ondelete="SET NULL"), nullable=True
    )
    answered_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    resolved_seq: Mapped[int | None] = mapped_column(Integer, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(UTC), nullable=False
    )


class FrameReview(Base):
    """A request from Popper to review the research frame, and the decision a person gave.

    The request and the decision are files; this row records who decided and when.
    """

    __tablename__ = "frame_reviews"
    __table_args__ = (
        UniqueConstraint("run_id", "sequence", name="uq_frame_reviews_sequence"),
        Index(
            "uq_frame_reviews_pending_run",
            "run_id",
            unique=True,
            postgresql_where=_PENDING_REVIEW,
            sqlite_where=_PENDING_REVIEW,
        ),
    )

    id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    run_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("research_runs.id", ondelete="RESTRICT"), nullable=False
    )
    sequence: Mapped[int] = mapped_column(Integer, nullable=False)
    request_storage_key: Mapped[str] = mapped_column(String(400), nullable=False)
    requested_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(UTC)
    )
    decision_storage_key: Mapped[str | None] = mapped_column(String(400))
    submitted_by_user_id: Mapped[UUID | None] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("users.id", ondelete="RESTRICT")
    )
    submitted_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class RunArtifact(Base):
    """A result file Popper produced for a run. Never changed once received."""

    __tablename__ = "run_artifacts"
    __table_args__ = (
        UniqueConstraint(
            "stage_run_id", "schema", "version", name="uq_run_artifacts_stage_schema_version"
        ),
        CheckConstraint(
            "kind IN ('paper_pdf', 'paper_tex', 'figure', 'results', 'other')",
            name="ck_run_artifacts_kind",
        ),
    )

    id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    run_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("research_runs.id", ondelete="RESTRICT"), nullable=False
    )
    kind: Mapped[str] = mapped_column(String(20), nullable=False)
    stage_run_id: Mapped[UUID | None] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("stage_runs.id")
    )
    schema_id: Mapped[str | None] = mapped_column("schema", String(160))
    version: Mapped[int | None] = mapped_column(Integer)
    is_primary: Mapped[bool] = mapped_column("primary", Boolean, default=False, nullable=False)
    review_round: Mapped[int | None] = mapped_column(Integer)
    artifact_metadata: Mapped[dict[str, Any]] = mapped_column(
        "metadata", JSON, default=dict, nullable=False
    )
    filename: Mapped[str] = mapped_column(String(255), nullable=False)
    content_type: Mapped[str] = mapped_column(String(100), nullable=False)
    storage_key: Mapped[str] = mapped_column(String(400), unique=True, nullable=False)
    size_bytes: Mapped[int] = mapped_column(BigInteger, nullable=False)
    sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(UTC)
    )


class StageRun(Base):
    __tablename__ = "stage_runs"
    __table_args__ = (
        CheckConstraint(
            "status IN ('PENDING','RUNNING','COMPLETED','ACCEPTED',"
            "'FAILED','STOPPED','SUPERSEDED')",
            name="ck_stage_runs_status",
        ),
        Index("ix_stage_runs_run_iteration_stage", "research_run_id", "iteration", "stage_key"),
    )
    id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    research_run_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("research_runs.id", ondelete="RESTRICT")
    )
    iteration: Mapped[int] = mapped_column(Integer, default=1)
    stage_key: Mapped[str] = mapped_column(String(100))
    engine_key: Mapped[str] = mapped_column(String(100))
    engine_run_id: Mapped[str | None] = mapped_column(String(200))
    prior_stage_run_id: Mapped[UUID | None] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("stage_runs.id")
    )
    origin_decision_id: Mapped[UUID | None] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("stage_decisions.id", use_alter=True, name="fk_stage_runs_origin_decision"),
    )
    status: Mapped[str] = mapped_column(String(20), default="PENDING")
    phase: Mapped[str | None] = mapped_column(String(32))
    step_key: Mapped[str | None] = mapped_column(String(100))
    waiting_input: Mapped[bool] = mapped_column(Boolean, default=False)
    open_gate: Mapped[dict[str, Any] | None] = mapped_column(JSON)
    input_refs: Mapped[list[dict[str, Any]]] = mapped_column(JSON, default=list)
    config_snapshot: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    tokens_used: Mapped[int] = mapped_column(BigInteger, nullable=False, default=0)
    last_source_seq: Mapped[int] = mapped_column(Integer, default=0)
    failure: Mapped[dict[str, Any] | None] = mapped_column(JSON)
    engine_unreachable_since: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(UTC)
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(UTC),
        onupdate=lambda: datetime.now(UTC),
    )
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class StageDecision(Base):
    __tablename__ = "stage_decisions"
    __table_args__ = (
        CheckConstraint(
            "action IN ('answer_gate','approve','comment','accept','send_back','rerun','stop')",
            name="ck_stage_decisions_action",
        ),
        CheckConstraint("actor IN ('user','system','pi')", name="ck_stage_decisions_actor"),
        CheckConstraint("status IN ('pending','applied')", name="ck_stage_decisions_status"),
        UniqueConstraint("stage_run_id", "gate_id", name="uq_stage_decisions_gate"),
    )
    id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    stage_run_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("stage_runs.id", ondelete="RESTRICT")
    )
    gate_id: Mapped[str | None] = mapped_column(String(200))
    action: Mapped[str] = mapped_column(String(32))
    payload: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    actor: Mapped[str] = mapped_column(String(20))
    reason: Mapped[str | None] = mapped_column(Text)
    status: Mapped[str] = mapped_column(String(20), default="applied")
    decided_by_user_id: Mapped[UUID | None] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("users.id", ondelete="SET NULL")
    )
    decided_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(UTC)
    )


PI_OPEN_STATUSES = ("queued", "sent", "decided", "awaiting_researcher")


class PiConsultation(Base):
    """One question the Platform put to the AI PI, and what came of the answer."""

    __tablename__ = "pi_consultations"
    __table_args__ = (
        CheckConstraint(
            "kind IN ('charter','gate_question','gate_review','stage_outcome','failure','close',"
            "'stage_review')",
            name="ck_pi_consultations_kind",
        ),
        CheckConstraint("authority IN ('pi','researcher')", name="ck_pi_consultations_authority"),
        CheckConstraint(
            "status IN ('queued','sent','decided','applied','awaiting_researcher',"
            "'endorsed','overridden','stale','failed')",
            name="ck_pi_consultations_status",
        ),
        Index("ix_pi_consultations_run_status", "research_run_id", "status"),
        Index("ix_pi_consultations_stage_kind", "stage_run_id", "kind"),
    )

    id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    research_run_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("research_runs.id", ondelete="RESTRICT"), nullable=False
    )
    stage_run_id: Mapped[UUID | None] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("stage_runs.id", ondelete="RESTRICT")
    )
    kind: Mapped[str] = mapped_column(String(32), nullable=False)
    gate_id: Mapped[str | None] = mapped_column(String(200))
    authority: Mapped[str] = mapped_column(String(20), nullable=False)
    status: Mapped[str] = mapped_column(String(24), nullable=False, default="queued")
    # The request without credentials: the model keys are added when it is sent.
    request: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False)
    result: Mapped[dict[str, Any] | None] = mapped_column(JSON)
    failure: Mapped[dict[str, Any] | None] = mapped_column(JSON)
    applied_decision_id: Mapped[UUID | None] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("stage_decisions.id", ondelete="SET NULL")
    )
    tokens_used: Mapped[int] = mapped_column(BigInteger, nullable=False, default=0)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(UTC)
    )
    sent_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    decided_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    resolved_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class PiNote(Base):
    """An entry in the research lab notebook the PI reads at every consultation."""

    __tablename__ = "pi_notes"
    __table_args__ = (
        CheckConstraint(
            "kind IN ('decision','lesson','risk','observation','question','directive',"
            "'override','brief','critique')",
            name="ck_pi_notes_kind",
        ),
        CheckConstraint("actor IN ('pi','user')", name="ck_pi_notes_actor"),
        Index("ix_pi_notes_run_created", "research_run_id", "created_at"),
    )

    id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    research_run_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("research_runs.id", ondelete="CASCADE"), nullable=False
    )
    consultation_id: Mapped[UUID | None] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("pi_consultations.id", ondelete="SET NULL")
    )
    kind: Mapped[str] = mapped_column(String(16), nullable=False)
    text: Mapped[str] = mapped_column(Text, nullable=False)
    stage_key: Mapped[str | None] = mapped_column(String(100))
    actor: Mapped[str] = mapped_column(String(8), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(UTC)
    )


def active_run_filter():
    return ResearchRun.status.in_(ACTIVE_RUN_STATUSES) | (
        (ResearchRun.status == "budget_exceeded") & ResearchRun.pipeline_key.is_not(None)
    )


class ModelProfile(Base):
    __tablename__ = "model_profiles"
    __table_args__ = (
        CheckConstraint("role IN ('stage','review')", name="ck_model_profiles_role"),
        CheckConstraint("scope = 'global'", name="ck_model_profiles_scope"),
        UniqueConstraint("role", "scope", name="uq_model_profiles_role_scope"),
    )
    id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    role: Mapped[str] = mapped_column(String(20))
    provider: Mapped[str] = mapped_column(String(32))
    base_url: Mapped[str | None] = mapped_column(String(500))
    model: Mapped[str] = mapped_column(String(200))
    api_key_encrypted: Mapped[str | None] = mapped_column(Text)
    extra: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    scope: Mapped[str] = mapped_column(String(20), default="global")
    updated_by_user_id: Mapped[UUID | None] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("users.id", ondelete="SET NULL")
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(UTC),
        onupdate=lambda: datetime.now(UTC),
    )


class IntegrationSecret(Base):
    __tablename__ = "integration_secrets"
    name: Mapped[str] = mapped_column(String(100), primary_key=True)
    value_encrypted: Mapped[str] = mapped_column(Text)
    updated_by_user_id: Mapped[UUID | None] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("users.id", ondelete="SET NULL")
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(UTC),
        onupdate=lambda: datetime.now(UTC),
    )


class EngineSettingsRow(Base):
    """The admin's overrides of one engine's settings. Defaults live in the engine."""

    __tablename__ = "engine_settings"
    engine_key: Mapped[str] = mapped_column(String(100), primary_key=True)
    values: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    updated_by_user_id: Mapped[UUID | None] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("users.id", ondelete="SET NULL")
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(UTC),
        onupdate=lambda: datetime.now(UTC),
    )


class PlatformSettingsRow(Base):
    """The single row of Platform behaviour settings, as the JSON of `PlatformSettings`."""

    __tablename__ = "platform_settings"
    __table_args__ = (CheckConstraint("id = 1", name="ck_platform_settings_single_row"),)
    id: Mapped[int] = mapped_column(Integer, primary_key=True, default=1)
    values: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    updated_by_user_id: Mapped[UUID | None] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("users.id", ondelete="SET NULL")
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(UTC),
        onupdate=lambda: datetime.now(UTC),
    )


class CostEntry(Base):
    """Tokens one model role used, as the increase since the last entry of the same source.

    Engines and the AI PI report running totals; each entry is the increase, so a month's
    usage is the sum of its entries. `source_key` makes a replayed report add nothing.
    """

    __tablename__ = "cost_entries"
    __table_args__ = (
        CheckConstraint("source IN ('stage','consultation')", name="ck_cost_entries_source"),
        UniqueConstraint("source_key", name="uq_cost_entries_source_key"),
        Index("ix_cost_entries_project_occurred", "project_id", "occurred_at"),
        Index("ix_cost_entries_source_id", "source_id"),
    )
    id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    project_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("projects.id", ondelete="RESTRICT"), nullable=False
    )
    run_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("research_runs.id", ondelete="RESTRICT"), nullable=False
    )
    source: Mapped[str] = mapped_column(String(16), nullable=False)
    # The stage run or consultation the totals belong to.
    source_id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), nullable=False)
    source_key: Mapped[str] = mapped_column(String(200), nullable=False)
    role: Mapped[str | None] = mapped_column(String(20))
    provider: Mapped[str | None] = mapped_column(String(32))
    model: Mapped[str | None] = mapped_column(String(200))
    input_tokens: Mapped[int] = mapped_column(BigInteger, nullable=False, default=0)
    output_tokens: Mapped[int] = mapped_column(BigInteger, nullable=False, default=0)
    occurred_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=lambda: datetime.now(UTC)
    )


class CostLedgerStart(Base):
    """When the ledger began. Spend before this moment was never recorded by month."""

    __tablename__ = "cost_ledger_start"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)


class WritingDocumentVersion(Base):
    """The paper of a writing run as the researcher edits it, one row per save. Version 0 is the
    paper the engine delivered and is not stored here; each save names the version it was made
    from, so two saves from one version cannot both land."""

    __tablename__ = "writing_document_versions"
    __table_args__ = (UniqueConstraint("run_id", "n", name="uq_writing_document_versions_run_n"),)

    id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    run_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("research_runs.id", ondelete="RESTRICT"), nullable=False
    )
    n: Mapped[int] = mapped_column(Integer, nullable=False)
    base_n: Mapped[int] = mapped_column(Integer, nullable=False)
    #: The paper as saved: title, abstract, keywords and sections, each sentence with who wrote it.
    paper: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False)
    #: What this save changed, as the editor lists it (sentences edited, paragraphs moved).
    changes: Mapped[list[dict[str, Any]]] = mapped_column(JSON, default=list, nullable=False)
    #: A version restored from: the save copies its paper.
    restored_from: Mapped[int | None] = mapped_column(Integer)
    user_id: Mapped[UUID | None] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("users.id", ondelete="SET NULL")
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(UTC), nullable=False
    )


#: Ids of writing-bank journals (`jr.*`) and paper templates (`pt.*`); short enough to be an
#: audit resource id.
WRITING_BANK_ID_LENGTH = 64


class WritingBankJournal(Base):
    """An admin's choice to offer a writing-bank journal to users. The journal itself lives in
    the bank; without a row it is not offered."""

    __tablename__ = "writing_bank_journals"
    journal_id: Mapped[str] = mapped_column(String(WRITING_BANK_ID_LENGTH), primary_key=True)
    enabled: Mapped[bool] = mapped_column(Boolean, nullable=False)
    updated_by_user_id: Mapped[UUID | None] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("users.id", ondelete="SET NULL")
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(UTC),
        onupdate=lambda: datetime.now(UTC),
        nullable=False,
    )


class WritingBankContext(Base):
    """An admin's settings for one research context (a bank paper template) of a journal.

    `enabled` is empty while the admin has not chosen, and the context then counts as enabled.
    At most one row is the default context, which also names the default journal.
    """

    __tablename__ = "writing_bank_contexts"
    __table_args__ = (
        Index(
            "uq_writing_bank_contexts_default",
            "is_default",
            unique=True,
            postgresql_where=text("is_default"),
            sqlite_where=text("is_default"),
        ),
    )
    journal_id: Mapped[str] = mapped_column(String(WRITING_BANK_ID_LENGTH), primary_key=True)
    context_id: Mapped[str] = mapped_column(String(WRITING_BANK_ID_LENGTH), primary_key=True)
    enabled: Mapped[bool | None] = mapped_column(Boolean)
    is_default: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    updated_by_user_id: Mapped[UUID | None] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("users.id", ondelete="SET NULL")
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(UTC),
        onupdate=lambda: datetime.now(UTC),
        nullable=False,
    )
