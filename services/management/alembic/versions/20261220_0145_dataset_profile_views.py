"""Record who saw a column's distribution in a dataset version's profile, before any seal.

Revision ID: 20261220_0145
Revises: 20261220_0144
"""

import sqlalchemy as sa

from alembic import op

revision = "20261220_0145"
down_revision = "20261220_0144"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "dataset_profile_views",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("dataset_id", sa.Uuid(), nullable=False),
        sa.Column("version_id", sa.Uuid(), nullable=False),
        sa.Column("column", sa.String(255), nullable=False),
        sa.Column("user_id", sa.Uuid(), nullable=False),
        sa.Column("first_viewed_at", sa.DateTime(timezone=True), nullable=False),
        sa.UniqueConstraint("version_id", "column", "user_id", name="uq_dataset_profile_views"),
    )
    op.create_index(
        "ix_dataset_profile_views_dataset_column", "dataset_profile_views", ["dataset_id", "column"]
    )


def downgrade() -> None:
    op.drop_index("ix_dataset_profile_views_dataset_column", table_name="dataset_profile_views")
    op.drop_table("dataset_profile_views")
