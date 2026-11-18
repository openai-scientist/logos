"""Store verified data cards of local dataset versions.

Revision ID: 20261117_0073
Revises: 20261117_0072
Create Date: 2026-11-13
"""

import sqlalchemy as sa

from alembic import op

revision = "20261117_0073"
down_revision = "20261117_0072"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("dataset_versions", sa.Column("local_card", sa.JSON(), nullable=True))


def downgrade() -> None:
    op.drop_column("dataset_versions", "local_card")
