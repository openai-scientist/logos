"""Tenants: every user and project belongs to one; existing ones join the default tenant.

Revision ID: 20261119_0078
Revises: 20261119_0077
Create Date: 2026-11-19
"""

from uuid import UUID

import sqlalchemy as sa

from alembic import op

revision = "20261119_0078"
down_revision = "20261119_0077"
branch_labels = None
depends_on = None

DEFAULT_TENANT_ID = UUID("00000000-0000-4000-8000-000000000001")


def upgrade() -> None:
    tenants = op.create_table(
        "tenants",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("name", sa.String(160), nullable=False, unique=True),
        sa.Column("data_region", sa.String(40), nullable=False),
        sa.Column("state", sa.String(20), nullable=False),
        sa.Column("created_by_user_id", sa.Uuid()),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
        ),
        sa.CheckConstraint("state IN ('active', 'suspended')", name="ck_tenants_state"),
    )
    op.bulk_insert(
        tenants,
        [{"id": DEFAULT_TENANT_ID, "name": "default", "data_region": "default", "state": "active"}],
    )
    for table in ("users", "projects"):
        with op.batch_alter_table(table) as batch:
            batch.add_column(sa.Column("tenant_id", sa.Uuid()))
        rows = sa.table(table, sa.column("tenant_id", sa.Uuid()))
        op.execute(rows.update().values(tenant_id=DEFAULT_TENANT_ID))
        with op.batch_alter_table(table) as batch:
            batch.alter_column("tenant_id", existing_type=sa.Uuid(), nullable=False)
            batch.create_foreign_key(
                f"fk_{table}_tenant", "tenants", ["tenant_id"], ["id"], ondelete="RESTRICT"
            )
            batch.create_index(f"ix_{table}_tenant_id", ["tenant_id"])


def downgrade() -> None:
    for table in ("projects", "users"):
        with op.batch_alter_table(table) as batch:
            batch.drop_index(f"ix_{table}_tenant_id")
            batch.drop_constraint(f"fk_{table}_tenant", type_="foreignkey")
            batch.drop_column("tenant_id")
    op.drop_table("tenants")
