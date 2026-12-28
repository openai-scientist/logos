"""A column's classification says when a person decided it; the assistant's reading has no date.

``decided_by_user_id`` goes empty when the user is deleted, so it cannot tell the two apart. Every
row written before was a person's and keeps its date.

Revision ID: 20261226_0143
Revises: 20261220_0142
Create Date: 2026-12-26
"""

import sqlalchemy as sa

from alembic import op

revision = "20261226_0143"
down_revision = "20261220_0142"
branch_labels = None
depends_on = None


def upgrade() -> None:
    with op.batch_alter_table("dataset_column_classifications") as batch:
        batch.alter_column(
            "decided_at",
            existing_type=sa.DateTime(timezone=True),
            nullable=True,
            server_default=None,
        )


def downgrade() -> None:
    op.execute("DELETE FROM dataset_column_classifications WHERE decided_at IS NULL")
    with op.batch_alter_table("dataset_column_classifications") as batch:
        batch.alter_column(
            "decided_at",
            existing_type=sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        )
