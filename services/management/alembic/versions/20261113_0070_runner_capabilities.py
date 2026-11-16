"""Store the computation capabilities reported by local runners.

Revision ID: 20261113_0070
Revises: 20261111_0069
Create Date: 2026-11-13
"""

import sqlalchemy as sa

from alembic import op

revision = "20261113_0070"
down_revision = "20261111_0069"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("runners", sa.Column("capabilities", sa.JSON(), nullable=True))
    op.add_column(
        "runners", sa.Column("capabilities_updated_at", sa.DateTime(timezone=True), nullable=True)
    )


def downgrade() -> None:
    op.drop_column("runners", "capabilities_updated_at")
    op.drop_column("runners", "capabilities")
