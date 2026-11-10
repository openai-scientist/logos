"""Stage finish asked: when the Platform asked a stage over its limit to end on its best output.

Revision ID: 20261104_0064
Revises: 20261104_0063
Create Date: 2026-11-04
"""

import sqlalchemy as sa

from alembic import op

revision = "20261104_0064"
down_revision = "20261104_0063"
branch_labels = None
depends_on = None


def upgrade() -> None:
    with op.batch_alter_table("stage_runs") as batch:
        batch.add_column(sa.Column("finish_asked_at", sa.DateTime(timezone=True), nullable=True))


def downgrade() -> None:
    with op.batch_alter_table("stage_runs") as batch:
        batch.drop_column("finish_asked_at")
