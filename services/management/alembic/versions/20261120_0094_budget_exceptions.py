"""Budget exceptions: an approved raise of the cap that holds until a date.

Revision ID: 20261120_0094
Revises: 20261120_0093
Create Date: 2026-11-20
"""

import sqlalchemy as sa

from alembic import op

revision = "20261120_0094"
down_revision = "20261120_0093"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "budget_allocations", sa.Column("expires_at", sa.DateTime(timezone=True), nullable=True)
    )


def downgrade() -> None:
    op.drop_column("budget_allocations", "expires_at")
