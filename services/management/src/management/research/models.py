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
    event,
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
    created_by_user_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("users.id", ondelete="RESTRICT"), nullable=False
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(UTC)
    )


#: The origin a Writing Workspace's writing gives its inputs: such a run is the Workspace's, so the
#: project's list of research runs leaves it out and its notices open the Workspace.
WORKSPACE_PACKAGE_ORIGIN = "execution_workspace_package"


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
    # A second file of the project, sent to the dataset stage as its validation source.
    validation_dataset_version_id: Mapped[UUID | None] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("dataset_versions.id", ondelete="RESTRICT"), nullable=True
    )
    # Project files sent to the dataset stage as the documentation of the dataset.
    documentation_file_ids: Mapped[list[str]] = mapped_column(
        JSON, nullable=False, default=list, server_default="[]"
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
    # Evidence rounds used: a send-back from a stage that published `evidence.records/v1` adds one.
    round: Mapped[int] = mapped_column(Integer, default=1, server_default="1", nullable=False)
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
        Index("ix_run_events_stage_created", "stage_run_id", "created_at"),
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
        Index("ix_run_gates_run", "run_id"),
        Index("ix_run_gates_stage_run", "stage_run_id"),
    )

    id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    run_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("research_runs.id", ondelete="CASCADE"), nullable=False
    )
    gate_key: Mapped[str] = mapped_column(String(200), nullable=False)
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


class RunArtifact(Base):
    """A result file Popper produced for a run. Never changed once received."""

    __tablename__ = "run_artifacts"
    __table_args__ = (
        UniqueConstraint(
            "stage_run_id", "schema", "version", name="uq_run_artifacts_stage_schema_version"
        ),
        Index("ix_run_artifacts_run", "run_id"),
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
        Index(
            "ix_stage_runs_open",
            "status",
            postgresql_where=text("status IN ('PENDING', 'RUNNING')"),
            sqlite_where=text("status IN ('PENDING', 'RUNNING')"),
        ),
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
    config_snapshot: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    tokens_used: Mapped[int] = mapped_column(BigInteger, nullable=False, default=0)
    last_source_seq: Mapped[int] = mapped_column(Integer, default=0)
    failure: Mapped[dict[str, Any] | None] = mapped_column(JSON)
    #: Set while the engine has not confirmed a create (no `engine_run_id` yet): since when it
    #: was first sent or found unreachable. The sweep sends the create again with the same id.
    create_unconfirmed_since: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    #: Set when that create stayed unconfirmed past the retry limit: the sweep stops sending it
    #: and an operator retries it (same command id) or concludes it with evidence.
    intervention_since: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(UTC)
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(UTC),
        onupdate=lambda: datetime.now(UTC),
    )
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    # When the engine was told to delete this run's directory (retention); the row stays.
    engine_purged_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    # When the sweep asked the engine to end this stage on its best output at its time limit.
    finish_asked_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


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
            "kind IN ('charter','gate_question','gate_review','stage_outcome','failure','close')",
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
        CheckConstraint("role IN ('stage','review','explore')", name="ck_model_profiles_role"),
        CheckConstraint("scope = 'global'", name="ck_model_profiles_scope"),
        UniqueConstraint("role", "scope", name="uq_model_profiles_role_scope"),
    )
    id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    role: Mapped[str] = mapped_column(String(20))
    provider: Mapped[str] = mapped_column(String(32))
    base_url: Mapped[str | None] = mapped_column(String(500))
    model: Mapped[str] = mapped_column(String(200))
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


class CredentialVersion(Base):
    """One version of a model role's API key, sealed by the SecretBox; the value never leaves
    except to the engine of a run. Saving a key adds a version and supersedes the one before;
    revoking one wipes its sealed value. The newest version decides: none means no key, a
    revoked one means no run may start until a new key is saved."""

    __tablename__ = "credential_versions"
    __table_args__ = (
        CheckConstraint(
            "state IN ('active', 'superseded', 'revoked')", name="ck_credential_versions_state"
        ),
        UniqueConstraint("role", "version", name="uq_credential_versions_version"),
    )
    id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    role: Mapped[str] = mapped_column(String(20), nullable=False)
    version: Mapped[int] = mapped_column(Integer, nullable=False)
    ciphertext: Mapped[str | None] = mapped_column(Text)
    state: Mapped[str] = mapped_column(String(20), nullable=False)
    created_by_user_id: Mapped[UUID | None] = mapped_column(Uuid(as_uuid=True))
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(UTC)
    )
    superseded_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    revoked_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    revoked_by_user_id: Mapped[UUID | None] = mapped_column(Uuid(as_uuid=True))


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


class CostEntry(Base):
    """Tokens one model role used, as the increase since the last entry of the same source.

    Engines and the AI PI report running totals; each entry is the increase, so a month's
    usage is the sum of its entries. `source_key` makes a replayed report add nothing.
    """

    __tablename__ = "cost_entries"
    __table_args__ = (
        CheckConstraint(
            "source IN ('stage','consultation','translation','workspace')",
            name="ck_cost_entries_source",
        ),
        UniqueConstraint("source_key", name="uq_cost_entries_source_key"),
        Index("ix_cost_entries_project_occurred", "project_id", "occurred_at"),
        Index("ix_cost_entries_occurred", "occurred_at"),
        Index("ix_cost_entries_source_id", "source_id"),
    )
    id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    # No foreign keys: a financial record outlives its project and run (see ledger_retention).
    project_id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), nullable=False)
    # Empty for a Workspace agent turn, which belongs to no research run.
    run_id: Mapped[UUID | None] = mapped_column(Uuid(as_uuid=True))
    source: Mapped[str] = mapped_column(String(16), nullable=False)
    # The stage run, consultation, translation or Workspace turn the totals belong to.
    source_id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), nullable=False)
    source_key: Mapped[str] = mapped_column(String(200), nullable=False)
    role: Mapped[str | None] = mapped_column(String(20))
    provider: Mapped[str | None] = mapped_column(String(32))
    model: Mapped[str | None] = mapped_column(String(200))
    input_tokens: Mapped[int] = mapped_column(BigInteger, nullable=False, default=0)
    output_tokens: Mapped[int] = mapped_column(BigInteger, nullable=False, default=0)
    # What the tokens cost under the rate card in force when the row was written.
    credits: Mapped[int] = mapped_column(BigInteger, nullable=False, default=0)
    rate_card_version: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    occurred_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=lambda: datetime.now(UTC)
    )


class BudgetAccount(Base):
    """A project's budget account in credits. Its cap is the sum of its allocations in force."""

    __tablename__ = "budget_accounts"
    __table_args__ = (
        CheckConstraint("state IN ('open', 'frozen', 'closed')", name="ck_budget_accounts_state"),
    )

    # No foreign key: a financial record outlives its project.
    project_id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True)
    state: Mapped[str] = mapped_column(String(20), nullable=False, default="open")
    frozen_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    #: Credits of cost rows deleted past retention: still charged, so a purge gives none back.
    purged_credits: Mapped[int] = mapped_column(
        BigInteger, nullable=False, default=0, server_default="0"
    )
    #: The newest cutoff a purge used: every purged row occurred before it.
    purged_before: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    #: What the exceptions that ended before `purged_before` keep in the cap, settled by the
    #: purge while their spend rows still existed.
    kept_credits: Mapped[int] = mapped_column(
        BigInteger, nullable=False, default=0, server_default="0"
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(UTC),
        onupdate=lambda: datetime.now(UTC),
    )


class BudgetAllocation(Base):
    """A change of a project's cap, only ever added. A raise holds once its `resource` approval
    is approved; a lowering (negative amount) holds at once."""

    __tablename__ = "budget_allocations"

    id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    project_id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), nullable=False, index=True)
    amount: Mapped[int] = mapped_column(BigInteger, nullable=False)
    reason: Mapped[str | None] = mapped_column(Text)
    approval_request_id: Mapped[UUID | None] = mapped_column(Uuid(as_uuid=True))
    #: Set on a budget exception: the raise holds until then; afterwards only what was spent
    #: under it stays in the cap.
    expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    created_by_user_id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(UTC)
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


class ProjectRecord(Base):
    """One fact of a project's research, appended when it happens and never changed or deleted
    while the project lives; removing the project removes its records.

    A record holds ids, words and references: never an estimate, an interval or a p value. A
    newer record replaces an older one by naming it in `supersedes`; the older one stays."""

    __tablename__ = "project_records"
    __table_args__ = (
        CheckConstraint(
            "kind IN ('stage_outcome', 'test', 'decision', 'answer', 'assumption', 'finding', "
            "'note', 'proposal', 'rival', 'premise', 'object', 'request', 'partition')",
            name="ck_project_records_kind",
        ),
        CheckConstraint(
            "source IN ('code', 'researcher', 'model')", name="ck_project_records_source"
        ),
        Index("ix_project_records_project_recorded", "project_id", "recorded_at"),
        Index("ix_project_records_claim", "project_id", "claim_key"),
    )

    id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    project_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("projects.id", ondelete="RESTRICT"), nullable=False
    )
    run_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("research_runs.id", ondelete="RESTRICT"), nullable=False
    )
    stage_run_id: Mapped[UUID | None] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("stage_runs.id", ondelete="RESTRICT")
    )
    kind: Mapped[str] = mapped_column(String(16), nullable=False)
    claim_key: Mapped[str | None] = mapped_column(String(400))
    claim_scope: Mapped[str | None] = mapped_column(String(64))
    hypothesis_ids: Mapped[list[str]] = mapped_column(
        JSON, nullable=False, default=list, server_default="[]"
    )
    snapshot_sha256: Mapped[str | None] = mapped_column(String(64))
    # The split digest of the rows the record was made on.
    rows: Mapped[str | None] = mapped_column(String(64))
    # When the fact happened, and when it was written: they differ for a backfilled record.
    observed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    recorded_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=lambda: datetime.now(UTC)
    )
    supersedes: Mapped[UUID | None] = mapped_column(Uuid(as_uuid=True))
    source: Mapped[str] = mapped_column(String(10), nullable=False, default="code")
    payload: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    # Names the fact a code writer records, so that writing it again adds nothing.
    dedupe_key: Mapped[str | None] = mapped_column(String(200), unique=True)


@event.listens_for(ProjectRecord, "before_update")
def _refuse_update(*_args: Any) -> None:
    raise ValueError("a project record is never changed: append a record that supersedes it")


@event.listens_for(ProjectRecord, "before_delete")
def _refuse_delete(*_args: Any) -> None:
    raise ValueError("a project record is never deleted")


OVERSIGHT_TARGET = "oversight"


class PendingPurge(Base):
    """A stored run that a service still has to delete. The row goes once the service says it is
    gone. ``engine_key`` is an engine key, or ``oversight`` for a consultation of the AI PI (then
    ``engine_run_id`` is the consultation id)."""

    __tablename__ = "pending_purges"
    __table_args__ = (
        UniqueConstraint("engine_key", "engine_run_id", name="uq_pending_purges_target"),
    )

    id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    engine_key: Mapped[str] = mapped_column(String(100), nullable=False)
    engine_run_id: Mapped[str] = mapped_column(String(200), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=lambda: datetime.now(UTC)
    )


class EngineCommand(Base):
    """One command the gateway sent to an engine, and what is known of its outcome.

    ``id`` is the command id: for a create it is the stage run id, which the engine dedupes, so
    sending it again is the query "did you get it". A command is ``sent`` until the engine
    answers: ``applied`` or ``rejected`` (with the engine's code), or ``unknown`` when the
    answer was lost. An unknown command is sent again with the same id, never a new one. It is
    written in its own transaction, so it records what was sent even when the caller rolls back.
    """

    __tablename__ = "engine_commands"
    __table_args__ = (
        CheckConstraint(
            "kind IN ('create', 'answer', 'pause', 'resume', 'finish', 'cancel', 'delete')",
            name="ck_engine_commands_kind",
        ),
        CheckConstraint(
            "state IN ('sent', 'applied', 'rejected', 'unknown')",
            name="ck_engine_commands_state",
        ),
        Index("ix_engine_commands_stage", "stage_run_id", "kind"),
        Index(
            "ix_engine_commands_unsettled",
            "first_sent_at",
            postgresql_where=text("settled_at IS NULL"),
            sqlite_where=text("settled_at IS NULL"),
        ),
    )

    id: Mapped[str] = mapped_column(String(200), primary_key=True)
    kind: Mapped[str] = mapped_column(String(20), nullable=False)
    engine_key: Mapped[str] = mapped_column(String(100), nullable=False)
    stage_run_id: Mapped[UUID | None] = mapped_column(Uuid(as_uuid=True))
    engine_run_id: Mapped[str | None] = mapped_column(String(200))
    payload_sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    state: Mapped[str] = mapped_column(String(20), nullable=False, default="sent")
    attempts: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    outcome_code: Mapped[str | None] = mapped_column(String(100))
    first_sent_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=lambda: datetime.now(UTC)
    )
    last_sent_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=lambda: datetime.now(UTC)
    )
    settled_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class BudgetHold(Base):
    """Tokens set aside for one stage run before its engine may spend them.

    `amount` is what the stage run may use in total; the engine is given no more. While the
    stage is PENDING or RUNNING, what it has not used yet (`amount - tokens_used`) counts against
    the project's monthly limit and the Platform's, so work already sent can never spend past
    them. The hold ends with its stage; the row stays as the record of what was granted.
    """

    __tablename__ = "budget_holds"
    __table_args__ = (CheckConstraint("amount >= 0", name="ck_budget_holds_amount"),)

    stage_run_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("stage_runs.id", ondelete="CASCADE"), primary_key=True
    )
    project_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("projects.id", ondelete="CASCADE"), nullable=False
    )
    amount: Mapped[int] = mapped_column(BigInteger, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=lambda: datetime.now(UTC)
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=lambda: datetime.now(UTC)
    )


#: A lease serves exactly one of a stage run, a PI consultation or a Workspace.
MODEL_LEASE_OWNER = (
    "(CASE WHEN stage_run_id IS NULL THEN 0 ELSE 1 END"
    " + CASE WHEN consultation_id IS NULL THEN 0 ELSE 1 END"
    " + CASE WHEN workspace_id IS NULL THEN 0 ELSE 1 END) = 1"
)


class ModelLease(Base):
    """A short-lived token an engine, the PI or a Workspace holds instead of a provider key, for
    one role of one stage run, one PI consultation or one Workspace. Only its SHA-256 is stored.
    The model gateway checks the stage or the consultation and the run (or the Workspace), the
    data use and the key on every call, so a pause, a revoked key or a withdrawn grant stops the
    next call."""

    __tablename__ = "model_leases"
    __table_args__ = (
        UniqueConstraint("token_sha256", name="uq_model_leases_token"),
        Index("ix_model_leases_stage_run", "stage_run_id"),
        Index("ix_model_leases_consultation", "consultation_id"),
        Index("ix_model_leases_workspace", "workspace_id"),
        CheckConstraint(MODEL_LEASE_OWNER, name="ck_model_leases_owner"),
        CheckConstraint(
            "workspace_id IS NOT NULL OR research_run_id IS NOT NULL",
            name="ck_model_leases_run",
        ),
    )

    id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    token_sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    #: Exactly one of these three: the stage run, the PI consultation or the Workspace the lease
    #: serves.
    stage_run_id: Mapped[UUID | None] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("stage_runs.id", ondelete="CASCADE")
    )
    consultation_id: Mapped[UUID | None] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("pi_consultations.id", ondelete="CASCADE")
    )
    workspace_id: Mapped[UUID | None] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("workspaces.id", ondelete="CASCADE")
    )
    #: The run of a stage's or a consultation's lease; none for a Workspace's.
    research_run_id: Mapped[UUID | None] = mapped_column(Uuid(as_uuid=True))
    project_id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), nullable=False)
    role: Mapped[str] = mapped_column(String(20), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=lambda: datetime.now(UTC)
    )
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    revoked_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    revoked_reason: Mapped[str | None] = mapped_column(String(60))
    calls: Mapped[int] = mapped_column(BigInteger, nullable=False, default=0)
    input_tokens: Mapped[int] = mapped_column(BigInteger, nullable=False, default=0)
    output_tokens: Mapped[int] = mapped_column(BigInteger, nullable=False, default=0)
    last_used_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class ReviewAssignment(Base):
    """A Project Manager asks one reviewer for an independent review of one run, on the snapshot
    (`subject_digest`) the run had then. Only the assigned reviewer may vote on its request."""

    __tablename__ = "review_assignments"
    __table_args__ = (
        CheckConstraint(
            "state IN ('assigned', 'declined', 'withdrawn', 'replaced', 'closed')",
            name="ck_review_assignments_state",
        ),
        Index("ix_review_assignments_reviewer", "reviewer_user_id", "state"),
        Index("ix_review_assignments_run", "run_id"),
        Index(
            "uq_review_assignments_assigned",
            "run_id",
            "reviewer_user_id",
            unique=True,
            postgresql_where=text("state = 'assigned'"),
            sqlite_where=text("state = 'assigned'"),
        ),
    )

    id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    project_id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), nullable=False)
    run_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("research_runs.id", ondelete="CASCADE"), nullable=False
    )
    reviewer_user_id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), nullable=False)
    assigned_by_user_id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), nullable=False)
    subject_digest: Mapped[str] = mapped_column(String(64), nullable=False)
    snapshot: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    approval_request_id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), nullable=False)
    state: Mapped[str] = mapped_column(String(20), nullable=False, default="assigned")
    reason: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=lambda: datetime.now(UTC)
    )
    closed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class TextTranslation(Base):
    """A paragraph a stage wrote in English, in the language the run's project is read in.

    Kept per run so a second download costs nothing and the tokens are the run's. ``translated``
    is False when no rewrite kept every number and name: ``text`` is then the English as written.
    """

    __tablename__ = "text_translations"
    __table_args__ = (
        UniqueConstraint("run_id", "language", "source_sha256", name="uq_text_translations_source"),
    )

    id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    run_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("research_runs.id", ondelete="CASCADE"), nullable=False
    )
    language: Mapped[str] = mapped_column(String(8), nullable=False)
    source_sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    text: Mapped[str] = mapped_column(Text, nullable=False)
    translated: Mapped[bool] = mapped_column(Boolean, nullable=False)
    # The tokens of the call that wrote this row and the rows written with it, on its first row.
    tokens_used: Mapped[int] = mapped_column(BigInteger, nullable=False, default=0)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=lambda: datetime.now(UTC)
    )


class ConflictDeclaration(Base):
    """A member declares a conflict of interest on a run; their independent review votes on it
    are refused from then on, whatever they say about their independence."""

    __tablename__ = "conflict_declarations"
    __table_args__ = (Index("ix_conflict_declarations_run_user", "run_id", "user_id"),)

    id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    project_id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), nullable=False)
    run_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("research_runs.id", ondelete="CASCADE"), nullable=False
    )
    user_id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), nullable=False)
    reason: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=lambda: datetime.now(UTC)
    )


class ExplorationNote(Base):
    """One question a researcher asked of the exploration rows of a run's table, with the code the
    explorer ran and the rows it returned. Every number in it is exploratory: the rows are the
    exploration part of the run's split, and ``split_digest`` names that split. A failed question
    is kept too (``status`` "error", a short ``message``)."""

    __tablename__ = "exploration_notes"
    __table_args__ = (
        CheckConstraint("status IN ('ok', 'error')", name="ck_exploration_notes_status"),
        Index("ix_exploration_notes_run", "research_run_id", "created_at"),
    )

    id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    research_run_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("research_runs.id", ondelete="CASCADE"), nullable=False
    )
    question: Mapped[str] = mapped_column(Text, nullable=False)
    code: Mapped[str | None] = mapped_column(Text)
    # At most 200 result rows; ``row_count`` is the size of the whole result.
    rows: Mapped[list[dict[str, Any]] | None] = mapped_column(JSON)
    row_count: Mapped[int | None] = mapped_column(Integer)
    columns: Mapped[list[str] | None] = mapped_column(JSON)
    chart: Mapped[dict[str, Any] | None] = mapped_column(JSON)
    refined_goal: Mapped[dict[str, Any] | None] = mapped_column(JSON)
    split_digest: Mapped[str] = mapped_column(String(64), nullable=False)
    df_version: Mapped[str | None] = mapped_column(String(40))
    status: Mapped[str] = mapped_column(String(8), nullable=False)
    message: Mapped[str | None] = mapped_column(String(300))
    created_by: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=lambda: datetime.now(UTC)
    )
