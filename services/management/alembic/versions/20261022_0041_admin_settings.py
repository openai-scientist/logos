"""Admin settings: engine setting overrides and the Platform behaviour settings.

Revision ID: 20261022_0041
Revises: 20261022_0040
Create Date: 2026-10-22
"""

import sqlalchemy as sa

from alembic import op

revision = "20261022_0041"
down_revision = "20261022_0040"
branch_labels = None
depends_on = None


def _audit_columns() -> list[sa.Column]:
    return [
        sa.Column("updated_by_user_id", sa.Uuid(), sa.ForeignKey("users.id", ondelete="SET NULL")),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
    ]


def upgrade() -> None:
    op.create_table(
        "engine_settings",
        sa.Column("engine_key", sa.String(100), primary_key=True),
        sa.Column("values", sa.JSON(), nullable=False),
        *_audit_columns(),
    )
    op.create_table(
        "platform_settings",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("values", sa.JSON(), nullable=False),
        *_audit_columns(),
        sa.CheckConstraint("id = 1", name="ck_platform_settings_single_row"),
    )


def downgrade() -> None:
    op.drop_table("platform_settings")
    op.drop_table("engine_settings")
