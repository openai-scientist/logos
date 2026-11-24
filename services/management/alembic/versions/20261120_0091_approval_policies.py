"""Approval policies: the read-only copy of each approval policy a project's settings published.

Revision ID: 20261120_0091
Revises: 20261120_0090
Create Date: 2026-11-20
"""

import sqlalchemy as sa

from alembic import op

revision = "20261120_0091"
down_revision = "20261120_0090"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "approval_policies",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("config_version_id", sa.Uuid(), nullable=False, unique=True),
        sa.Column("project_id", sa.Uuid(), nullable=False),
        sa.Column("version", sa.Integer(), nullable=False),
        sa.Column("policy_version", sa.String(40), nullable=False),
        sa.Column("rules", sa.JSON(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=True),
    )
    op.create_index("ix_approval_policies_project_id", "approval_policies", ["project_id"])


def downgrade() -> None:
    op.drop_index("ix_approval_policies_project_id", table_name="approval_policies")
    op.drop_table("approval_policies")
