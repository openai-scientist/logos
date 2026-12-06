"""A run may name project files as the documentation of its dataset.

Revision ID: 20261109_0067
Revises: 20261106_0066
Create Date: 2026-11-09
"""

import sqlalchemy as sa

from alembic import op

revision = "20261109_0067"
down_revision = "20261106_0066"
branch_labels = None
depends_on = None


def upgrade() -> None:
    with op.batch_alter_table("research_runs") as batch:
        batch.add_column(
            sa.Column("documentation_file_ids", sa.JSON(), nullable=False, server_default="[]")
        )


def downgrade() -> None:
    with op.batch_alter_table("research_runs") as batch:
        batch.drop_column("documentation_file_ids")
