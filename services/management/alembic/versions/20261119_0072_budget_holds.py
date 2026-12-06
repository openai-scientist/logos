"""Hold the tokens a stage run may use before its engine is given them.

Revision ID: 20261119_0072
Revises: 20261119_0071
Create Date: 2026-11-19
"""

import sqlalchemy as sa

from alembic import op

revision = "20261119_0072"
down_revision = "20261119_0071"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "budget_holds",
        sa.Column(
            "stage_run_id",
            sa.Uuid(),
            sa.ForeignKey("stage_runs.id", ondelete="CASCADE"),
            primary_key=True,
        ),
        sa.Column(
            "project_id",
            sa.Uuid(),
            sa.ForeignKey("projects.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("amount", sa.BigInteger(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint("amount >= 0", name="ck_budget_holds_amount"),
    )


def downgrade() -> None:
    op.drop_table("budget_holds")
