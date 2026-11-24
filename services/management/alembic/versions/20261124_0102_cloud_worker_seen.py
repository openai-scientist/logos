"""When the cloud worker last called the Platform, so a queued job of a stored file can say that
no runner is online.

Revision ID: 20261124_0102
Revises: 20261122_0101
Create Date: 2026-11-24
"""

import sqlalchemy as sa

from alembic import op

revision = "20261124_0102"
down_revision = "20261122_0101"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "cloud_worker_seen",
        sa.Column("name", sa.String(16), primary_key=True),
        sa.Column("last_seen_at", sa.DateTime(timezone=True), nullable=False),
    )


def downgrade() -> None:
    op.drop_table("cloud_worker_seen")
