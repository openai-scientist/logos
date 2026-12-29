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

    A Workspace turn reports running totals; each entry is the increase, so a month's usage is
    the sum of its entries. Explore writes one entry per request to the model. Entries of the
    retired pipeline (`stage`, `consultation`, `translation`) stay: the ledger is append-only.
    `source_key` makes a replayed report add nothing.
    """

    __tablename__ = "cost_entries"
    __table_args__ = (
        CheckConstraint(
            "source IN ('stage','consultation','translation','workspace','explore')",
            name="ck_cost_entries_source",
        ),
        UniqueConstraint("source_key", name="uq_cost_entries_source_key"),
        Index("ix_cost_entries_project_occurred", "project_id", "occurred_at"),
        Index("ix_cost_entries_occurred", "occurred_at"),
        Index("ix_cost_entries_source_id", "source_id"),
    )
    id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    # No foreign keys: a financial record outlives its project (see ledger_retention).
    project_id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), nullable=False)
    # Whose work used the tokens; empty for an entry written before this was kept.
    user_id: Mapped[UUID | None] = mapped_column(Uuid(as_uuid=True))
    # The old research run of a pipeline entry; empty for a Workspace turn.
    run_id: Mapped[UUID | None] = mapped_column(Uuid(as_uuid=True))
    source: Mapped[str] = mapped_column(String(16), nullable=False)
    # The Workspace turn or the call of Explore (or, for an old entry, the stage run) the
    # totals belong to.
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


class ModelLease(Base):
    """A short-lived token a Workspace holds instead of a provider key. Only its SHA-256 is
    stored. The model gateway checks the Workspace, the data use and the key on every call, so a
    revoked key or a withdrawn grant stops the next call."""

    __tablename__ = "model_leases"
    __table_args__ = (
        UniqueConstraint("token_sha256", name="uq_model_leases_token"),
        Index("ix_model_leases_workspace", "workspace_id"),
    )

    id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    token_sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    workspace_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("workspaces.id", ondelete="CASCADE"), nullable=False
    )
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
