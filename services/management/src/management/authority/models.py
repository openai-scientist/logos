"""Authority: approval requests, votes and the receipts that prove who decided what, on which
version of an object.

A receipt and a vote are written once and never changed (a database trigger refuses it on
Postgres); a correction is a new row. Every vote and receipt names the digest of the object
version it was given on, so an approval can never move to another version.
"""

from datetime import UTC, datetime
from typing import Any
from uuid import UUID, uuid4

from sqlalchemy import (
    JSON,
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
)
from sqlalchemy.orm import Mapped, mapped_column

from management.db.base import Base

#: The six kinds of authority (one approval machine, the kind is an attribute).
KINDS = (
    "scientific_commitment",
    "independent_review",
    "resource",
    "data_use",
    "data_release",
    "governance_change",
)
REQUEST_STATES = (
    "requested",
    "in_review",
    "changes_requested",
    "approved",
    "rejected",
    "superseded",
    "withdrawn",
)
OPEN_STATES = ("requested", "in_review", "changes_requested")
VOTE_OUTCOMES = ("approve", "reject", "request_changes")
#: `answered` and `unknown` are decisions on a question (a gate); `approved` ends a request.
RECEIPT_OUTCOMES = ("approved", "answered", "unknown")


def _one_of(column: str, values: tuple[str, ...]) -> str:
    return f"{column} IN (" + ", ".join(f"'{v}'" for v in values) + ")"


def _now() -> datetime:
    return datetime.now(UTC)


class ApprovalRequest(Base):
    """A request for one kind of authority over one object version (its digest)."""

    __tablename__ = "approval_requests"
    __table_args__ = (
        CheckConstraint(_one_of("kind", KINDS), name="ck_approval_requests_kind"),
        CheckConstraint(_one_of("state", REQUEST_STATES), name="ck_approval_requests_state"),
        CheckConstraint("required_votes >= 1", name="ck_approval_requests_votes"),
        Index("ix_approval_requests_project_state", "project_id", "state"),
        Index("ix_approval_requests_subject", "subject_type", "subject_id"),
    )

    id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    #: Not a foreign key: authority evidence outlives the project it was about.
    project_id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), nullable=False)
    kind: Mapped[str] = mapped_column(String(32), nullable=False)
    subject_type: Mapped[str] = mapped_column(String(40), nullable=False)
    subject_id: Mapped[str] = mapped_column(String(64), nullable=False)
    subject_version: Mapped[int | None] = mapped_column(Integer)
    subject_digest: Mapped[str] = mapped_column(String(64), nullable=False)
    #: What the request asks, for the approver to read (amount, reason, ...); no secrets.
    summary: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    requested_by_user_id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), nullable=False)
    #: The caller's key: asking again with it returns the request already made.
    idempotency_key: Mapped[str] = mapped_column(String(200), nullable=False, unique=True)
    #: Which project roles may approve (`manager`, ...), read from the policy at creation.
    approver_roles: Mapped[list[str]] = mapped_column(JSON, nullable=False)
    required_votes: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    policy_version: Mapped[str] = mapped_column(String(40), nullable=False)
    state: Mapped[str] = mapped_column(String(20), nullable=False, default="requested")
    close_reason: Mapped[str | None] = mapped_column(Text)
    version: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    due_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=True, default=_now
    )
    closed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class ApprovalVote(Base):
    """One person's vote on one request, on the digest they saw. Written once."""

    __tablename__ = "approval_votes"
    __table_args__ = (
        CheckConstraint(_one_of("outcome", VOTE_OUTCOMES), name="ck_approval_votes_outcome"),
        UniqueConstraint("request_id", "voter_user_id", name="uq_approval_votes_voter"),
    )

    id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    request_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("approval_requests.id", ondelete="RESTRICT"), nullable=False
    )
    voter_user_id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), nullable=False)
    subject_digest: Mapped[str] = mapped_column(String(64), nullable=False)
    outcome: Mapped[str] = mapped_column(String(20), nullable=False)
    reason: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=True, default=_now
    )


class ApprovalPolicy(Base):
    """A read-only copy of the approval policy a project's configuration version published.

    The configuration pushes it once per version (the unique key makes a second push a no-op);
    the source of truth stays the configuration version. `rules` holds what the policy asks:
    `review_before_lock` (a Design Workspace plan is locked only after an independent critique).
    """

    __tablename__ = "approval_policies"
    __table_args__ = (
        Index("uq_approval_policies_project_version", "project_id", "version", unique=True),
    )

    id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    config_version_id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), nullable=False, unique=True)
    project_id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), nullable=False, index=True)
    #: The configuration version number, newest in force.
    version: Mapped[int] = mapped_column(Integer, nullable=False)
    #: The name written on each request and receipt made under it: `project-v<version>`.
    policy_version: Mapped[str] = mapped_column(String(40), nullable=False)
    rules: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=True, default=_now
    )


class AuthorityReceipt(Base):
    """Proof that a person with the authority decided, on one object version. Written once.

    One receipt per approval request, and one per answered question (`decision_ref`).
    `project_id` is not a foreign key: a receipt outlives what it was about.
    """

    __tablename__ = "authority_receipts"
    __table_args__ = (
        CheckConstraint(_one_of("kind", KINDS), name="ck_authority_receipts_kind"),
        CheckConstraint(_one_of("outcome", RECEIPT_OUTCOMES), name="ck_authority_receipts_outcome"),
        UniqueConstraint("approval_request_id", name="uq_authority_receipts_request"),
        UniqueConstraint("decision_ref", name="uq_authority_receipts_decision"),
        Index("ix_authority_receipts_subject", "subject_type", "subject_id"),
    )

    id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    project_id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), nullable=False)
    kind: Mapped[str] = mapped_column(String(32), nullable=False)
    subject_type: Mapped[str] = mapped_column(String(40), nullable=False)
    subject_id: Mapped[str] = mapped_column(String(64), nullable=False)
    subject_version: Mapped[int | None] = mapped_column(Integer)
    subject_digest: Mapped[str] = mapped_column(String(64), nullable=False)
    outcome: Mapped[str] = mapped_column(String(20), nullable=False)
    decided_by_user_id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), nullable=False)
    on_behalf_of_user_id: Mapped[UUID | None] = mapped_column(Uuid(as_uuid=True))
    approval_request_id: Mapped[UUID | None] = mapped_column(Uuid(as_uuid=True))
    #: The question this answers, for a decision on a question: `gate:<stage run>:<gate>`.
    decision_ref: Mapped[str | None] = mapped_column(String(200))
    #: The votes that made it, by id, for an approval.
    vote_ids: Mapped[list[str]] = mapped_column(JSON, nullable=False, default=list)
    policy_version: Mapped[str] = mapped_column(String(40), nullable=False)
    previous_receipt_id: Mapped[UUID | None] = mapped_column(Uuid(as_uuid=True))
    #: sha256 of the receipt's own fields, so a copy can be checked against it.
    receipt_sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=True, default=_now
    )


APPEND_ONLY_TRIGGERS = (
    "CREATE TRIGGER authority_receipts_append_only BEFORE UPDATE OR DELETE ON "
    "authority_receipts FOR EACH ROW EXECUTE FUNCTION audit_refuse_change()",
    "CREATE TRIGGER approval_votes_append_only BEFORE UPDATE OR DELETE ON approval_votes "
    "FOR EACH ROW EXECUTE FUNCTION audit_refuse_change()",
)


@event.listens_for(Base.metadata, "after_create")
def _append_only(target, connection, tables=(), **_kw) -> None:
    """Install the guard where tables are created without migrations (Postgres tests). The
    function comes from the audit models, created by their listener first."""
    names = {table.name for table in tables}
    if (
        connection.dialect.name != "postgresql"
        or not {
            "authority_receipts",
            "approval_votes",
        }
        <= names
    ):
        return
    for statement in APPEND_ONLY_TRIGGERS:
        connection.exec_driver_sql(statement)
