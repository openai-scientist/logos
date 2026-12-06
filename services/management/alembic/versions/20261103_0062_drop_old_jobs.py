"""Drop the bundle seals and the job replay pointer: no job kind uses them any more.

Revision ID: 20261103_0062
Revises: 20261102_0061
Create Date: 2026-11-03
"""

import sqlalchemy as sa

from alembic import op

revision = "20261103_0062"
down_revision = "20261102_0061"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.drop_table("research_bundle_seals")
    with op.batch_alter_table("runner_jobs") as batch:
        batch.drop_index("ix_runner_jobs_replay_of")
        batch.drop_constraint("fk_runner_jobs_replay_of", type_="foreignkey")
        batch.drop_column("replay_of_job_id")


def downgrade() -> None:
    with op.batch_alter_table("runner_jobs") as batch:
        batch.add_column(sa.Column("replay_of_job_id", sa.Uuid(), nullable=True))
        batch.create_foreign_key(
            "fk_runner_jobs_replay_of",
            "runner_jobs",
            ["replay_of_job_id"],
            ["id"],
            ondelete="RESTRICT",
        )
        batch.create_index("ix_runner_jobs_replay_of", ["replay_of_job_id"])
    op.create_table(
        "research_bundle_seals",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("seal_id", sa.Uuid(), nullable=False),
        sa.Column("stage_run_id", sa.Uuid(), nullable=False),
        sa.Column("experiment_id", sa.String(length=100), nullable=False),
        sa.Column("sha256", sa.String(length=64), nullable=False),
        sa.Column("calibration", sa.JSON(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["seal_id"], ["research_seals.id"], ondelete="RESTRICT"),
        sa.ForeignKeyConstraint(["stage_run_id"], ["stage_runs.id"], ondelete="RESTRICT"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("seal_id", "experiment_id", name="uq_research_bundle_seals_experiment"),
    )
