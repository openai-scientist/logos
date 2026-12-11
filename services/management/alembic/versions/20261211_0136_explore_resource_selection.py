"""Keep explicit resource selections on Explore sessions.

Revision ID: 20261211_0136
Revises: 20261211_0135
"""

import sqlalchemy as sa

from alembic import op

revision = "20261211_0136"
down_revision = "20261211_0135"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "project_explore_sessions",
        sa.Column("dataset_resources", sa.JSON(), nullable=False, server_default="{}"),
    )


def downgrade() -> None:
    op.drop_column("project_explore_sessions", "dataset_resources")
