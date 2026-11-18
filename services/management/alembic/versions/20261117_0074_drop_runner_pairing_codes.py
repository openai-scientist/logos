"""Remove the retired Local Node pairing-code table.

Revision ID: 20261117_0074
Revises: 20261117_0073
Create Date: 2026-11-17
"""

import sqlalchemy as sa

from alembic import op

revision = "20261117_0074"
down_revision = "20261117_0073"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.drop_index("ix_runner_pairing_codes_project", table_name="runner_pairing_codes")
    op.drop_table("runner_pairing_codes")


def downgrade() -> None:
    op.create_table(
        "runner_pairing_codes",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("project_id", sa.Uuid(), nullable=False),
        sa.Column("name", sa.String(length=160), nullable=False),
        sa.Column("code_digest", sa.String(length=64), nullable=False),
        sa.Column("created_by_user_id", sa.Uuid(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("used_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("runner_id", sa.Uuid(), nullable=True),
        sa.ForeignKeyConstraint(["project_id"], ["projects.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["created_by_user_id"], ["users.id"], ondelete="RESTRICT"),
        sa.ForeignKeyConstraint(["runner_id"], ["runners.id"], ondelete="SET NULL"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("code_digest"),
    )
    op.create_index("ix_runner_pairing_codes_project", "runner_pairing_codes", ["project_id"])
