"""Persist package combine summary and relation suggestions on dataset_versions.

Revision ID: 20261210_0128
Revises: 20261210_0127
"""

import sqlalchemy as sa

from alembic import op

revision = "20261210_0128"
down_revision = "20261210_0127"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("dataset_versions", sa.Column("combine_summary", sa.JSON(), nullable=True))
    op.add_column("dataset_versions", sa.Column("relation_suggestions", sa.JSON(), nullable=True))


def downgrade() -> None:
    op.drop_column("dataset_versions", "relation_suggestions")
    op.drop_column("dataset_versions", "combine_summary")
