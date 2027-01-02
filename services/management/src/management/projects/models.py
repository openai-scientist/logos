from datetime import UTC, datetime
from uuid import UUID, uuid4

from sqlalchemy import (
    JSON,
    BigInteger,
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

#: The project's readable name in its address (``projects.slugs``), unique in its tenant.
SLUG_MAX = 60
SLUG_UNIQUE = "uq_projects_tenant_slug"


class Project(Base):
    __tablename__ = "projects"
    __table_args__ = (
        CheckConstraint(
            "status IN ('draft', 'data_ready', 'researching', 'needs_review', 'completed')",
            name="ck_projects_status",
        ),
        UniqueConstraint("tenant_id", "slug", name=SLUG_UNIQUE),
    )

    id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    # The creator's tenant; the project and everything in it never leave it.
    tenant_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("tenants.id", ondelete="RESTRICT"),
        nullable=False,
        index=True,
    )
    name: Mapped[str] = mapped_column(String(160), nullable=False)
    #: Set when the project is created and kept through renames, so shared links keep working.
    slug: Mapped[str] = mapped_column(String(SLUG_MAX), nullable=False)
    description: Mapped[str | None] = mapped_column(Text)
    domain: Mapped[str | None] = mapped_column(String(160))
    objective: Mapped[str | None] = mapped_column(Text)
    tags: Mapped[list[str]] = mapped_column(JSON, nullable=False, default=list)
    # Research progress. Archiving is tracked separately so a restore keeps the progress.
    status: Mapped[str] = mapped_column(String(20), nullable=False, default="draft")
    archived_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    #: The most tokens it may use in a month, set by a Platform Admin; empty for the Platform's
    #: default (``projects/token_ceiling.py``).
    token_ceiling: Mapped[int | None] = mapped_column(BigInteger)
    owner_user_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("users.id", ondelete="RESTRICT"), nullable=False, index=True
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(UTC)
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(UTC),
        onupdate=lambda: datetime.now(UTC),
    )


class ProjectMembership(Base):
    __tablename__ = "project_memberships"
    __table_args__ = (
        CheckConstraint(
            "role_code IN ('project_manager', 'researcher', 'reviewer')",
            name="ck_project_memberships_role",
        ),
        CheckConstraint(
            "status IN ('invited', 'active', 'revoked')", name="ck_project_memberships_status"
        ),
        # One open row per user and project: an invitation or a membership, never both.
        Index(
            "uq_project_membership_open",
            "user_id",
            "project_id",
            unique=True,
            postgresql_where=text("status IN ('invited', 'active')"),
            sqlite_where=text("status IN ('invited', 'active')"),
        ),
    )

    id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    project_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("projects.id", ondelete="RESTRICT", name="fk_project_memberships_project"),
        nullable=False,
        index=True,
    )
    user_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("users.id", ondelete="RESTRICT"), nullable=False, index=True
    )
    role_code: Mapped[str] = mapped_column(String(32), nullable=False)
    status: Mapped[str] = mapped_column(String(20), nullable=False, default="active")
    created_by_user_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("users.id", ondelete="RESTRICT"), nullable=False
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(UTC)
    )
    revoked_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    # Set while the row is, or was, an invitation: `invited` grants nothing until accepted.
    invite_sent_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    invite_expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


# Every notice kind, as the SQL list both notice tables check against.
NOTICE_KINDS = (
    "'run_awaiting_review', 'run_finished', 'added_to_project', "
    "'run_commented', 'project_invited', 'invite_accepted', 'invite_declined', "
    "'member_role_changed', 'removed_from_project', 'integration_failed', "
    "'budget_warning', 'budget_exceeded', 'approval_requested', 'release_shared', "
    "'dataset_pending_approval', 'dataset_approved', 'dataset_rejected', "
    "'link_requested', 'link_decided', 'link_answered', 'workspace_assigned', "
    "'design_submitted', 'design_decided', "
    "'study_finished', 'tokens_requested', 'design_assigned', 'tokens_decided', "
    "'documents_read', 'studies_added', 'studies_low', 'plan_ending'"
)


class Notification(Base):
    """An in-app notice for one user. It carries no text; the client words it from `kind`."""

    __tablename__ = "notifications"
    __table_args__ = (
        CheckConstraint(f"kind IN ({NOTICE_KINDS})", name="ck_notifications_kind"),
        Index("ix_notifications_recipient", "recipient_user_id", "read_at", "created_at"),
        Index("ix_notifications_project", "project_id"),
    )

    id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    recipient_user_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("users.id", ondelete="CASCADE"), nullable=False
    )
    kind: Mapped[str] = mapped_column(String(32), nullable=False)
    project_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("projects.id", ondelete="CASCADE"), nullable=False
    )
    actor_user_id: Mapped[UUID | None] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("users.id", ondelete="SET NULL")
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(UTC)
    )
    read_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    # Dataset notices name the dataset; a decision may carry the manager's note.
    dataset_id: Mapped[UUID | None] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("datasets.id", ondelete="CASCADE")
    )
    note: Mapped[str | None] = mapped_column(Text)
    # A Workspace notice names its Workspace and what in it (a link's id), for the client to
    # open; it goes with the Workspace.
    workspace_id: Mapped[UUID | None] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("workspaces.id", ondelete="CASCADE")
    )
    subject_id: Mapped[str | None] = mapped_column(String(64))


class NotificationEmail(Base):
    """A notice queued for email. Written with the notice; sent after commit by the dispatcher.

    Separate from ``Notification`` because email follows the project's switch, not the
    member's in-app choice: a member who turned in-app off still gets the email.
    """

    __tablename__ = "notification_emails"
    __table_args__ = (
        CheckConstraint(f"kind IN ({NOTICE_KINDS})", name="ck_notification_emails_kind"),
        CheckConstraint(
            "status IN ('pending', 'sending', 'sent', 'failed', 'skipped')",
            name="ck_notification_emails_status",
        ),
        Index("ix_notification_emails_status", "status", "created_at"),
    )

    id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    recipient_user_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("users.id", ondelete="CASCADE"), nullable=False
    )
    kind: Mapped[str] = mapped_column(String(32), nullable=False)
    project_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("projects.id", ondelete="CASCADE"), nullable=False
    )
    actor_user_id: Mapped[UUID | None] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("users.id", ondelete="SET NULL")
    )
    status: Mapped[str] = mapped_column(String(16), nullable=False, default="pending")
    attempts: Mapped[int] = mapped_column(nullable=False, default=0)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(UTC)
    )
    sent_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class ProjectFile(Base):
    """A document attached to a project. It is read as documentation, never as data."""

    __tablename__ = "project_files"
    __table_args__ = (
        CheckConstraint(
            "kind IN ('pdf', 'docx', 'csv', 'excel', 'text')", name="ck_project_files_kind"
        ),
        Index("ix_project_files_project_created", "project_id", "created_at"),
    )

    id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    project_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("projects.id", ondelete="RESTRICT"), nullable=False
    )
    kind: Mapped[str] = mapped_column(String(16), nullable=False)
    original_filename: Mapped[str] = mapped_column(String(255), nullable=False)
    #: The name the file was uploaded under, kept once a content name renamed the file.
    uploaded_filename: Mapped[str | None] = mapped_column(String(255))
    content_type: Mapped[str] = mapped_column(String(100), nullable=False)
    storage_key: Mapped[str] = mapped_column(String(400), unique=True, nullable=False)
    size_bytes: Mapped[int] = mapped_column(BigInteger, nullable=False)
    sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    created_by_user_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("users.id", ondelete="RESTRICT"), nullable=False
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(UTC)
    )


class DocumentClassification(Base):
    """A machine suggestion and an independent human decision for a project file."""

    __tablename__ = "document_classifications"
    project_file_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("project_files.id", ondelete="CASCADE"), primary_key=True
    )
    sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    status: Mapped[str] = mapped_column(String(20), nullable=False, default="queued")
    suggestion: Mapped[str | None] = mapped_column(String(16))
    rationale: Mapped[str | None] = mapped_column(Text)
    model: Mapped[str | None] = mapped_column(String(200))
    prompt_version: Mapped[str | None] = mapped_column(String(32))
    error: Mapped[str | None] = mapped_column(Text)
    attempts: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    next_run_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    lease_id: Mapped[UUID | None] = mapped_column(Uuid(as_uuid=True))
    confirmed_type: Mapped[str | None] = mapped_column(String(16))
    confirmed_by: Mapped[UUID | None] = mapped_column(Uuid(as_uuid=True))
    confirmed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(UTC)
    )


class SpendingAlert(Base):
    """A budget alert already sent: one per project, month and kind."""

    __tablename__ = "spending_alerts"
    __table_args__ = (
        CheckConstraint(
            "kind IN ('budget_warning', 'budget_exceeded')", name="ck_spending_alerts_kind"
        ),
        UniqueConstraint("project_id", "period", "kind", name="uq_spending_alerts_period_kind"),
    )

    id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    project_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("projects.id", ondelete="CASCADE"), nullable=False
    )
    # The month, YYYY-MM, in the project's timezone when the alert was sent.
    period: Mapped[str] = mapped_column(String(7), nullable=False)
    kind: Mapped[str] = mapped_column(String(32), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(UTC)
    )


class NotificationPreference(Base):
    """One member's notice choices in one project. No row means the defaults."""

    __tablename__ = "notification_preferences"
    __table_args__ = (
        UniqueConstraint("project_id", "user_id", name="uq_notification_preferences_member"),
    )

    id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    project_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("projects.id", ondelete="CASCADE"), nullable=False
    )
    user_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("users.id", ondelete="CASCADE"), nullable=False
    )
    # {group: {"in_app": bool, "email": bool}}, only the groups the member saved.
    events: Mapped[dict] = mapped_column(JSON, nullable=False, default=dict)
    digest: Mapped[dict] = mapped_column(JSON, nullable=False, default=dict)
    quiet_hours: Mapped[dict] = mapped_column(JSON, nullable=False, default=dict)
    version: Mapped[int] = mapped_column(nullable=False, default=0)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(UTC)
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(UTC)
    )


class LegalHold(Base):
    """While one is not released, nothing of its project is deleted."""

    __tablename__ = "legal_holds"

    id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    # No foreign key: a released hold stays as evidence after its project is deleted.
    project_id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), index=True)
    reason: Mapped[str] = mapped_column(Text, nullable=False)
    placed_by_user_id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), nullable=False)
    placed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    release_request_id: Mapped[UUID | None] = mapped_column(Uuid(as_uuid=True))


class TokenRequestRecord(Base):
    """A member's request for a higher monthly token limit, and its answer. It stands until
    ``expires_at``, when the month's tokens start again. ``token_limit``: the limit an approval
    set; empty when the limit was lifted instead."""

    __tablename__ = "token_requests"
    __table_args__ = (
        CheckConstraint(
            "status IN ('open', 'approved', 'rejected')", name="ck_token_requests_status"
        ),
        Index("ix_token_requests_project", "project_id", "created_at"),
        Index(
            "uq_token_requests_open",
            "project_id",
            "requested_by_user_id",
            unique=True,
            postgresql_where=text("status = 'open'"),
            sqlite_where=text("status = 'open'"),
        ),
    )

    id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    project_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("projects.id", ondelete="CASCADE"), nullable=False
    )
    requested_by_user_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("users.id", ondelete="RESTRICT"), nullable=False
    )
    message: Mapped[str | None] = mapped_column(Text)
    status: Mapped[str] = mapped_column(String(20), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    asked_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    decided_by_user_id: Mapped[UUID | None] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("users.id", ondelete="RESTRICT")
    )
    decided_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    reason: Mapped[str | None] = mapped_column(Text)
    token_limit: Mapped[int | None] = mapped_column(BigInteger)


class ReportComment(Base):
    """What a member wrote about the report of a study (`workspace.studies`)."""

    __tablename__ = "report_comments"
    __table_args__ = (Index("ix_report_comments_study", "project_id", "study_id", "created_at"),)

    id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    project_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("projects.id", ondelete="CASCADE"), nullable=False
    )
    study_id: Mapped[str] = mapped_column(String(64), nullable=False)
    author_user_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("users.id", ondelete="RESTRICT"), nullable=False
    )
    body: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=lambda: datetime.now(UTC)
    )
    edited_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class ReportApproval(Base):
    """A Project Manager's word that one line of a study is the final report. It is a label: it
    opens and blocks nothing. ``fingerprint`` is of the Runs it was given for, so a report that
    changed since says so. A withdrawn or replaced one stays, for the history."""

    __tablename__ = "report_approvals"
    __table_args__ = (
        Index(
            "uq_report_approvals_standing",
            "project_id",
            "study_id",
            "line_id",
            unique=True,
            postgresql_where=text("withdrawn_at IS NULL"),
            sqlite_where=text("withdrawn_at IS NULL"),
        ),
    )

    id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    project_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("projects.id", ondelete="CASCADE"), nullable=False
    )
    study_id: Mapped[str] = mapped_column(String(64), nullable=False)
    line_id: Mapped[str] = mapped_column(String(64), nullable=False)
    fingerprint: Mapped[str] = mapped_column(String(64), nullable=False)
    approved_by_user_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("users.id", ondelete="RESTRICT"), nullable=False
    )
    approved_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=lambda: datetime.now(UTC)
    )
    withdrawn_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
