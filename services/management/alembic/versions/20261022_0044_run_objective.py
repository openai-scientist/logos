"""Add `research_runs.objective` (the researcher's text for a dataset run).

Revision ID: 20261022_0044
Revises: 20261022_0043
Create Date: 2026-10-22
"""

import sqlalchemy as sa

from alembic import op

revision = "20261022_0044"
down_revision = "20261022_0043"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("research_runs", sa.Column("objective", sa.Text(), nullable=True))


def downgrade() -> None:
    with op.batch_alter_table("research_runs") as batch:
        batch.drop_column("objective")
