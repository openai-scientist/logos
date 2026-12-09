"""Store detailed Explore explanations.

Revision ID: 20261210_0125
Revises: 20261210_0124
"""

import sqlalchemy as sa

from alembic import op

revision = "20261210_0125"
down_revision = "20261210_0124"
branch_labels = None
depends_on = None


def upgrade():
    op.add_column("project_explore_steps", sa.Column("explanation_status", sa.String(10)))
    op.add_column("project_explore_steps", sa.Column("explanation_detail", sa.JSON()))


def downgrade():
    op.drop_column("project_explore_steps", "explanation_detail")
    op.drop_column("project_explore_steps", "explanation_status")
