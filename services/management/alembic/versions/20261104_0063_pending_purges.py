"""Pending purges: stored engine runs and consultations a service has still to delete.

Revision ID: 20261104_0063
Revises: 20261103_0062
Create Date: 2026-11-04
"""

import sqlalchemy as sa

from alembic import op

revision = "20261104_0063"
down_revision = "20261103_0062"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "pending_purges",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("engine_key", sa.String(length=100), nullable=False),
        sa.Column("engine_run_id", sa.String(length=200), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("engine_key", "engine_run_id", name="uq_pending_purges_target"),
    )
    with op.batch_alter_table("stage_runs") as batch:
        batch.add_column(sa.Column("engine_purged_at", sa.DateTime(timezone=True), nullable=True))


def downgrade() -> None:
    with op.batch_alter_table("stage_runs") as batch:
        batch.drop_column("engine_purged_at")
    op.drop_table("pending_purges")
