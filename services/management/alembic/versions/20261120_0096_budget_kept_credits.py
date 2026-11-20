"""What ended budget exceptions keep in the cap, settled when a ledger purge removes their rows.

Revision ID: 20261120_0096
Revises: 20261120_0095
Create Date: 2026-11-20
"""

import sqlalchemy as sa

from alembic import op

revision = "20261120_0096"
down_revision = "20261120_0095"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "budget_accounts",
        sa.Column("kept_credits", sa.BigInteger(), nullable=False, server_default="0"),
    )


def downgrade() -> None:
    op.drop_column("budget_accounts", "kept_credits")
