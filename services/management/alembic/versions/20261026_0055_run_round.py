"""Count the evidence rounds of a research run.

Revision ID: 20261026_0055
Revises: 20261026_0054
Create Date: 2026-10-26
"""

import sqlalchemy as sa

from alembic import op

revision = "20261026_0055"
down_revision = "20261026_0054"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "research_runs",
        sa.Column("round", sa.Integer(), nullable=False, server_default="1"),
    )


def downgrade() -> None:
    with op.batch_alter_table("research_runs") as batch:
        batch.drop_column("round")
