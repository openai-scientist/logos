"""Name the stage run's "create sent, not confirmed yet" time for what it is.

Revision ID: 20261120_0087
Revises: 20261120_0086
Create Date: 2026-11-20
"""

from alembic import op

revision = "20261120_0087"
down_revision = "20261120_0086"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.alter_column(
        "stage_runs", "engine_unreachable_since", new_column_name="create_unconfirmed_since"
    )


def downgrade() -> None:
    op.alter_column(
        "stage_runs", "create_unconfirmed_since", new_column_name="engine_unreachable_since"
    )
