"""Add `runner_jobs.attempts`, the number of times a job was claimed.

Revision ID: 20261026_0051
Revises: 20261025_0050
Create Date: 2026-10-26
"""

import sqlalchemy as sa

from alembic import op

revision = "20261026_0051"
down_revision = "20261025_0050"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "runner_jobs",
        sa.Column("attempts", sa.Integer(), nullable=False, server_default="0"),
    )


def downgrade() -> None:
    op.drop_column("runner_jobs", "attempts")
