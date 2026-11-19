"""Dataset classifications (rows only added) and data-use grants.

Revision ID: 20261119_0077
Revises: 20261119_0076
Create Date: 2026-11-19
"""

import sqlalchemy as sa

from alembic import op

revision = "20261119_0077"
down_revision = "20261119_0076"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "dataset_classifications",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("dataset_id", sa.Uuid(), nullable=False, index=True),
        sa.Column("project_id", sa.Uuid(), nullable=False, index=True),
        sa.Column("level", sa.String(20), nullable=False),
        sa.Column("reason", sa.Text()),
        sa.Column("approval_request_id", sa.Uuid()),
        sa.Column("created_by_user_id", sa.Uuid(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint(
            "level IN ('public', 'internal', 'confidential', 'restricted')",
            name="ck_dataset_classifications_level",
        ),
    )
    op.create_table(
        "data_use_grants",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("project_id", sa.Uuid(), nullable=False, index=True),
        sa.Column("dataset_id", sa.Uuid(), nullable=False, index=True),
        sa.Column("purpose", sa.Text(), nullable=False),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("digest", sa.String(64), nullable=False),
        sa.Column("approval_request_id", sa.Uuid(), nullable=False),
        sa.Column("requested_by_user_id", sa.Uuid(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("revoked_at", sa.DateTime(timezone=True)),
        sa.Column("revoked_by_user_id", sa.Uuid()),
    )


def downgrade() -> None:
    op.drop_table("data_use_grants")
    op.drop_table("dataset_classifications")
