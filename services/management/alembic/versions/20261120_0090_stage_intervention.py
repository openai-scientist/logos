"""Stage intervention: a create left unconfirmed past the retry limit waits for an operator.

Revision ID: 20261120_0090
Revises: 20261120_0089
Create Date: 2026-11-20
"""

import sqlalchemy as sa

from alembic import op

revision = "20261120_0090"
down_revision = "20261120_0089"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "stage_runs", sa.Column("intervention_since", sa.DateTime(timezone=True), nullable=True)
    )


def downgrade() -> None:
    op.drop_column("stage_runs", "intervention_since")
