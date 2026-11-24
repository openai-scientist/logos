"""Add `runner_jobs`, the queue of analysis work between the engines and the runner.

Revision ID: 20261025_0049
Revises: 20261022_0048
Create Date: 2026-10-25
"""

import sqlalchemy as sa

from alembic import op

revision = "20261025_0049"
down_revision = "20261022_0048"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "runner_jobs",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("stage_run_id", sa.Uuid(), nullable=False),
        sa.Column("engine_key", sa.String(length=100), nullable=False),
        sa.Column("dataset_version_id", sa.Uuid(), nullable=False),
        sa.Column("kind", sa.String(length=32), nullable=False),
        sa.Column("request", sa.JSON(), nullable=False),
        sa.Column("state", sa.String(length=16), nullable=False),
        sa.Column("claimed_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("result", sa.JSON(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint(
            "state IN ('queued', 'running', 'finished')", name="ck_runner_jobs_state"
        ),
        sa.ForeignKeyConstraint(["stage_run_id"], ["stage_runs.id"], ondelete="RESTRICT"),
        sa.ForeignKeyConstraint(
            ["dataset_version_id"], ["dataset_versions.id"], ondelete="RESTRICT"
        ),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_runner_jobs_state_created", "runner_jobs", ["state", "created_at"])
    op.create_index("ix_runner_jobs_stage_run", "runner_jobs", ["stage_run_id"])


def downgrade() -> None:
    op.drop_index("ix_runner_jobs_stage_run", table_name="runner_jobs")
    op.drop_index("ix_runner_jobs_state_created", table_name="runner_jobs")
    op.drop_table("runner_jobs")
