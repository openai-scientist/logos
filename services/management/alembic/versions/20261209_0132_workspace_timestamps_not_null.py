"""Workspace timestamps the models declare NOT NULL: the tables were created nullable.

Revision ID: 20261209_0132
Revises: 20261209_0131
Create Date: 2026-12-09
"""

import sqlalchemy as sa

from alembic import op

revision = "20261209_0132"
down_revision = "20261209_0131"
branch_labels = None
depends_on = None

COLUMNS = (
    ("workspaces", "created_at"),
    ("agent_sessions", "created_at"),
    ("study_records", "created_at"),
    ("workspace_inputs", "pinned_at"),
)


def upgrade() -> None:
    for table, column in COLUMNS:
        op.execute(sa.text(f"UPDATE {table} SET {column} = now() WHERE {column} IS NULL"))
        with op.batch_alter_table(table) as batch:
            batch.alter_column(column, existing_type=sa.DateTime(timezone=True), nullable=False)


def downgrade() -> None:
    for table, column in COLUMNS:
        with op.batch_alter_table(table) as batch:
            batch.alter_column(column, existing_type=sa.DateTime(timezone=True), nullable=True)
