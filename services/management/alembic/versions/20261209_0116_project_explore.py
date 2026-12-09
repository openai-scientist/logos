"""Project exploration threads and steps.

Revision ID: 20261209_0116
Revises: 20261209_0115
"""

import sqlalchemy as sa

from alembic import op

revision = "20261209_0116"
down_revision = "20261209_0115"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "project_explore_threads",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column(
            "project_id",
            sa.Uuid(),
            sa.ForeignKey("projects.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("title", sa.String(200), nullable=False),
        sa.Column("dataset_version_ids", sa.JSON(), nullable=False),
        sa.Column("created_by", sa.Uuid(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index(
        "ix_project_explore_threads_project",
        "project_explore_threads",
        ["project_id", "created_at"],
    )
    op.create_table(
        "project_explore_steps",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column(
            "thread_id",
            sa.Uuid(),
            sa.ForeignKey("project_explore_threads.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column(
            "parent_step_id",
            sa.Uuid(),
            sa.ForeignKey("project_explore_steps.id", ondelete="CASCADE"),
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
        sa.Column("tables", sa.JSON(), nullable=False),
        sa.Column("df_version", sa.String(40)),
        sa.Column("explanation", sa.String(600)),
        sa.Column("dialog", sa.JSON()),
        sa.Column("created_by", sa.Uuid(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint("status IN ('ok', 'error')", name="ck_project_explore_steps_status"),
    )
    op.create_index(
        "ix_project_explore_steps_thread", "project_explore_steps", ["thread_id", "created_at"]
    )


def downgrade() -> None:
    op.drop_index("ix_project_explore_steps_thread", table_name="project_explore_steps")
    op.drop_table("project_explore_steps")
    op.drop_index("ix_project_explore_threads_project", table_name="project_explore_threads")
    op.drop_table("project_explore_threads")
