"""An exploration step keeps the columns of the table it was asked over.

A column may be named personal after the answer: without them nobody can tell whether the answer
may be sent to a model again. A step kept before has none.

Revision ID: 20261226_0144
Revises: 20261226_0143
Create Date: 2026-12-26
"""

import sqlalchemy as sa

from alembic import op

revision = "20261226_0144"
down_revision = "20261226_0143"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("workspace_exploration_steps", sa.Column("table_columns", sa.JSON()))


def downgrade() -> None:
    op.drop_column("workspace_exploration_steps", "table_columns")
