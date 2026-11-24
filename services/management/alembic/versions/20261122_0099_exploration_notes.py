"""Exploration notes: a question about the exploration rows of a run's table, and its answer.

Revision ID: 20261122_0099
Revises: 20261121_0098
Create Date: 2026-11-22
"""

import sqlalchemy as sa

from alembic import op

revision = "20261122_0099"
down_revision = "20261121_0098"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "exploration_notes",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column(
            "research_run_id",
            sa.Uuid(),
            sa.ForeignKey("research_runs.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("question", sa.Text(), nullable=False),
        sa.Column("code", sa.Text()),
        sa.Column("rows", sa.JSON()),
        sa.Column("row_count", sa.Integer()),
        sa.Column("columns", sa.JSON()),
        sa.Column("chart", sa.JSON()),
        sa.Column("refined_goal", sa.JSON()),
        sa.Column("split_digest", sa.String(64), nullable=False),
        sa.Column("df_version", sa.String(40)),
        sa.Column("status", sa.String(8), nullable=False),
        sa.Column("message", sa.String(300)),
        sa.Column("created_by", sa.Uuid(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint("status IN ('ok', 'error')", name="ck_exploration_notes_status"),
    )
    op.create_index(
        "ix_exploration_notes_run", "exploration_notes", ["research_run_id", "created_at"]
    )


def downgrade() -> None:
    op.drop_index("ix_exploration_notes_run", table_name="exploration_notes")
    op.drop_table("exploration_notes")
