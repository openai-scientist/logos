"""Let a runner job point to the job it replays.

Revision ID: 20261026_0056
Revises: 20261026_0055
Create Date: 2026-10-26
"""

import sqlalchemy as sa

from alembic import op

revision = "20261026_0056"
down_revision = "20261026_0055"
branch_labels = None
depends_on = None


def upgrade() -> None:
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


def downgrade() -> None:
    with op.batch_alter_table("runner_jobs") as batch:
        batch.drop_index("ix_runner_jobs_replay_of")
        batch.drop_constraint("fk_runner_jobs_replay_of", type_="foreignkey")
        batch.drop_column("replay_of_job_id")
