from datetime import UTC, datetime
from enum import StrEnum
from uuid import UUID, uuid4

from sqlalchemy import (
    CheckConstraint,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    String,
    UniqueConstraint,
    Uuid,
    text,
)
from sqlalchemy.orm import Mapped, mapped_column

from management.core.roles import PlatformRole
from management.db.base import Base


class UserStatus(StrEnum):
    ACTIVE = "active"
    SUSPENDED = "suspended"


#: The tenant of a single-organisation deployment; created by the migration that adds tenants.
DEFAULT_TENANT_ID = UUID("00000000-0000-4000-8000-000000000001")


class Tenant(Base):
    """An organisation: every user and project belongs to exactly one, and nothing crosses."""

    __tablename__ = "tenants"
    __table_args__ = (CheckConstraint("state IN ('active', 'suspended')", name="ck_tenants_state"),)

    id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    name: Mapped[str] = mapped_column(String(160), nullable=False, unique=True)
    data_region: Mapped[str] = mapped_column(String(40), nullable=False, default="default")
    state: Mapped[str] = mapped_column(String(20), nullable=False, default="active")
    created_by_user_id: Mapped[UUID | None] = mapped_column(Uuid(as_uuid=True))
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(UTC)
    )


class User(Base):
    __tablename__ = "users"
    __table_args__ = (CheckConstraint("status IN ('active', 'suspended')", name="ck_users_status"),)

    id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    tenant_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("tenants.id", ondelete="RESTRICT"),
        nullable=False,
        default=DEFAULT_TENANT_ID,
        index=True,
    )
    email: Mapped[str] = mapped_column(String(320), nullable=False)
    email_normalized: Mapped[str] = mapped_column(String(320), unique=True, nullable=False)
    display_name: Mapped[str | None] = mapped_column(String(200))
    status: Mapped[str] = mapped_column(String(32), nullable=False, default=UserStatus.ACTIVE)
    # When the user first chose a name, or the name came from Google or an admin. Empty: the
    # app asks for a name before anything else.
    onboarded_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    # When the user proved the email with a one-time code. Empty: the account cannot sign in.
    email_verified_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    # Google's ID of the account that may sign in as this user, set at the first Google
    # sign-in. Signing in by email never touches it.
    google_subject: Mapped[str | None] = mapped_column(String(255), unique=True)
    last_login_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    # The admin who created the account; empty for a self-registered one.
    created_by_user_id: Mapped[UUID | None] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("users.id", ondelete="SET NULL", name="fk_users_created_by_user"),
    )
    avatar_storage_key: Mapped[str | None] = mapped_column(String(400))
    avatar_content_type: Mapped[str | None] = mapped_column(String(32))
    # When the sign-in details were last emailed to an admin-created user.
    invite_sent_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(UTC)
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(UTC),
        onupdate=lambda: datetime.now(UTC),
    )


class AuthSession(Base):
    __tablename__ = "auth_sessions"

    id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    user_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True
    )
    token_digest: Mapped[str] = mapped_column(String(64), unique=True, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(UTC)
    )
    last_seen_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    idle_expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    absolute_expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    revoked_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    #: The last time the person entered a re-authentication code in this session.
    reauthenticated_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class EmailOtp(Base):
    """The one-time code of one user for one purpose, with the counters that limit its use.

    The row stays after the code is used, so the limits keep applying to the next code.
    """

    __tablename__ = "email_otps"
    __table_args__ = (
        CheckConstraint(
            "purpose IN ('sign_in', 'reauth')",
            name="ck_email_otps_purpose",
        ),
        UniqueConstraint("user_id", "purpose", name="uq_email_otps_user_purpose"),
        UniqueConstraint("link_token_digest", name="uq_email_otps_link_token_digest"),
    )

    id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    user_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("users.id", ondelete="CASCADE"), nullable=False
    )
    purpose: Mapped[str] = mapped_column(String(32), nullable=False)
    # A keyed digest, never the code. Empty once the code is used or withdrawn.
    code_digest: Mapped[str | None] = mapped_column(String(64))
    # The sign-in link sent with the code; it expires with the code. Empty once used.
    link_token_digest: Mapped[str | None] = mapped_column(String(64))
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    # Checks made against the current code.
    attempts: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    # Wrong checks since the last success or lock; a new code does not reset it.
    failed_attempts: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    locked_until: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    sent_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    # Codes issued inside the current one-hour window.
    send_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    send_window_started_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False
    )


class UserPlatformRole(Base):
    __tablename__ = "user_platform_roles"
    __table_args__ = (
        CheckConstraint("role_code = 'platform_admin'", name="ck_user_platform_roles_code"),
    )

    user_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("users.id", ondelete="CASCADE"), primary_key=True
    )
    role_code: Mapped[str] = mapped_column(
        String(32), nullable=False, default=PlatformRole.PLATFORM_ADMIN
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(UTC)
    )


class TenantMembership(Base):
    """A person's membership of a tenant with a tenant role: `admin` (Tenant Admin: users,
    tenant members, sign-outs in the tenant) or `member`. Ending one keeps the row; joining
    again is a new row, so at most one is active per person and tenant."""

    __tablename__ = "tenant_memberships"
    __table_args__ = (
        CheckConstraint("role IN ('admin', 'member')", name="ck_tenant_memberships_role"),
        CheckConstraint("status IN ('active', 'ended')", name="ck_tenant_memberships_status"),
        Index(
            "uq_tenant_memberships_active",
            "tenant_id",
            "user_id",
            unique=True,
            postgresql_where=text("status = 'active'"),
            sqlite_where=text("status = 'active'"),
        ),
    )

    id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    tenant_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("tenants.id", ondelete="RESTRICT"), nullable=False
    )
    user_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True
    )
    role: Mapped[str] = mapped_column(String(20), nullable=False)
    status: Mapped[str] = mapped_column(String(20), nullable=False, default="active")
    #: Who granted it: a Tenant Admin, or the Platform Operator naming the first one.
    granted_by_user_id: Mapped[UUID | None] = mapped_column(Uuid(as_uuid=True))
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=True, default=lambda: datetime.now(UTC)
    )
    ended_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
