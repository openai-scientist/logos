"""Exploration threads of a data Workspace: the questions asked of its table with Data Formulator
and their answers, with the parent step of a follow-up and the agent's dialog (server-side only).

Revision ID: 20261209_0116
Revises: 20261208_0113
Create Date: 2026-12-09
"""

import sqlalchemy as sa

from alembic import op

revision = "20261209_0116"
down_revision = "20261209_0115"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "workspace_exploration_threads",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column(
            "workspace_id",
            sa.Uuid(),
            sa.ForeignKey("workspaces.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("title", sa.String(200), nullable=False),
        sa.Column("created_by", sa.Uuid(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index(
        "ix_workspace_exploration_threads_ws",
        "workspace_exploration_threads",
        ["workspace_id", "created_at"],
    )
    op.create_table(
        "workspace_exploration_steps",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column(
            "thread_id",
            sa.Uuid(),
            sa.ForeignKey("workspace_exploration_threads.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column(
            "parent_step_id",
            sa.Uuid(),
            sa.ForeignKey("workspace_exploration_steps.id", ondelete="CASCADE"),
        ),
        sa.Column("question", sa.Text(), nullable=False),
        sa.Column("status", sa.String(8), nullable=False),
        sa.Column("message", sa.String(300)),
        sa.Column("code", sa.Text()),
        sa.Column("rows", sa.JSON()),
        sa.Column("row_count", sa.Integer()),
        sa.Column("columns", sa.JSON()),
        sa.Column("chart", sa.JSON()),
        sa.Column("refined_goal", sa.JSON()),
        sa.Column("part", sa.String(20), nullable=False),
        sa.Column("rows_read", sa.Integer(), nullable=False),
        sa.Column("with_outcome", sa.Boolean(), nullable=False),
        sa.Column("df_version", sa.String(40)),
        sa.Column("dialog", sa.JSON()),
        sa.Column("created_by", sa.Uuid(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint(
            "status IN ('ok', 'error')", name="ck_workspace_exploration_steps_status"
        ),
    )
    op.create_index(
        "ix_workspace_exploration_steps_thread",
        "workspace_exploration_steps",
        ["thread_id", "created_at"],
    )


def downgrade() -> None:
    op.drop_index("ix_workspace_exploration_steps_thread", table_name="workspace_exploration_steps")
    op.drop_table("workspace_exploration_steps")
    op.drop_index("ix_workspace_exploration_threads_ws", table_name="workspace_exploration_threads")
    op.drop_table("workspace_exploration_threads")
