"""Legal holds on projects.

Revision ID: 20261119_0080
Revises: 20261119_0079
Create Date: 2026-11-19
"""

import sqlalchemy as sa

from alembic import op

revision = "20261119_0080"
down_revision = "20261119_0079"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "legal_holds",
        sa.Column("id", sa.Uuid(), primary_key=True),
        # No foreign key: a released hold stays as evidence after its project is deleted.
        sa.Column("project_id", sa.Uuid(), nullable=False, index=True),
        sa.Column("reason", sa.Text(), nullable=False),
        sa.Column("placed_by_user_id", sa.Uuid(), nullable=False),
        sa.Column("placed_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("release_request_id", sa.Uuid()),
    )


def downgrade() -> None:
    op.drop_table("legal_holds")
