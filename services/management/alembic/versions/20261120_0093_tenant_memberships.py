"""Tenant memberships: the Tenant Admin role. Each Platform Admin of the default tenant becomes
its Tenant Admin, so a single-organisation deployment keeps managing its users.

Revision ID: 20261120_0093
Revises: 20261120_0092
Create Date: 2026-11-20
"""

from datetime import UTC, datetime
from uuid import UUID, uuid4

import sqlalchemy as sa

from alembic import op

revision = "20261120_0093"
down_revision = "20261120_0092"
branch_labels = None
depends_on = None

DEFAULT_TENANT = UUID("00000000-0000-4000-8000-000000000001")


def upgrade() -> None:
    op.create_table(
        "tenant_memberships",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column(
            "tenant_id", sa.Uuid(), sa.ForeignKey("tenants.id", ondelete="RESTRICT"), nullable=False
        ),
        sa.Column(
            "user_id", sa.Uuid(), sa.ForeignKey("users.id", ondelete="CASCADE"), nullable=False
        ),
        sa.Column("role", sa.String(20), nullable=False),
        sa.Column("status", sa.String(20), nullable=False),
        sa.Column("granted_by_user_id", sa.Uuid(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("ended_at", sa.DateTime(timezone=True), nullable=True),
        sa.CheckConstraint("role IN ('admin', 'member')", name="ck_tenant_memberships_role"),
        sa.CheckConstraint("status IN ('active', 'ended')", name="ck_tenant_memberships_status"),
    )
    op.create_index("ix_tenant_memberships_user_id", "tenant_memberships", ["user_id"])
    op.create_index(
        "uq_tenant_memberships_active",
        "tenant_memberships",
        ["tenant_id", "user_id"],
        unique=True,
        postgresql_where=sa.text("status = 'active'"),
        sqlite_where=sa.text("status = 'active'"),
    )
    bind = op.get_bind()
    admins = bind.execute(
        sa.text(
            "SELECT r.user_id, u.tenant_id FROM user_platform_roles r "
            "JOIN users u ON u.id = r.user_id"
        )
    ).all()
    memberships = sa.table(
        "tenant_memberships",
        sa.column("id", sa.Uuid()),
        sa.column("tenant_id", sa.Uuid()),
        sa.column("user_id", sa.Uuid()),
        sa.column("role", sa.String()),
        sa.column("status", sa.String()),
        sa.column("created_at", sa.DateTime(timezone=True)),
    )
    now = datetime.now(UTC)
    rows = [
        {"id": uuid4(), "tenant_id": UUID(str(tenant)), "user_id": UUID(str(user)),
         "role": "admin", "status": "active", "created_at": now}
        for user, tenant in admins
        if UUID(str(tenant)) == DEFAULT_TENANT
    ]  # fmt: skip
    if rows:
        op.bulk_insert(memberships, rows)


def downgrade() -> None:
    op.drop_index("uq_tenant_memberships_active", table_name="tenant_memberships")
    op.drop_index("ix_tenant_memberships_user_id", table_name="tenant_memberships")
    op.drop_table("tenant_memberships")
