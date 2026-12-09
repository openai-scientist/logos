"""Add timing to project explore steps.

Revision ID: 20261209_0122
Revises: 20261209_0121
"""

import sqlalchemy as sa

from alembic import op

revision = "20261209_0122"
down_revision = "20261209_0121"
branch_labels = None
depends_on = None


def upgrade():
    op.add_column(
        "project_explore_steps", sa.Column("started_at", sa.DateTime(timezone=True), nullable=True)
    )
    op.add_column("project_explore_steps", sa.Column("duration_ms", sa.Integer(), nullable=True))


def downgrade():
    op.drop_column("project_explore_steps", "duration_ms")
    op.drop_column("project_explore_steps", "started_at")
