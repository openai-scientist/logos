"""A plain-language explanation of each Data Formulator answer, kept on its exploration step.

Revision ID: 20261209_0115
Revises: 20261209_0114
Create Date: 2026-12-09
"""

import sqlalchemy as sa

from alembic import op

revision = "20261209_0115"
down_revision = "20261209_0114"
branch_labels = None
depends_on = None


def upgrade() -> None:
    with op.batch_alter_table("workspace_exploration_steps") as batch:
        batch.add_column(sa.Column("explanation", sa.String(600)))


def downgrade() -> None:
    with op.batch_alter_table("workspace_exploration_steps") as batch:
        batch.drop_column("explanation")
