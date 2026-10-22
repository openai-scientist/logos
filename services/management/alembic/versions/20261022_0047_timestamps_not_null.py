"""Timestamps of spending alerts and notice preferences are always set.

The rows were always written with these columns, but the tables allowed NULL, unlike their
models. Rows from before this change keep their values; a NULL becomes the current time.

Revision ID: 20261022_0047
Revises: 20261022_0046
Create Date: 2026-10-22
"""

import sqlalchemy as sa

from alembic import op

revision = "20261022_0047"
down_revision = "20261022_0046"
branch_labels = None
depends_on = None

COLUMNS = {
    "spending_alerts": ("created_at",),
    "notification_preferences": ("created_at", "updated_at"),
}


def upgrade() -> None:
    for table, columns in COLUMNS.items():
        with op.batch_alter_table(table) as batch:
            for column in columns:
                op.execute(
                    f"UPDATE {table} SET {column} = CURRENT_TIMESTAMP WHERE {column} IS NULL"
                )
                batch.alter_column(column, existing_type=sa.DateTime(timezone=True), nullable=False)


def downgrade() -> None:
    for table, columns in COLUMNS.items():
        with op.batch_alter_table(table) as batch:
            for column in columns:
                batch.alter_column(column, existing_type=sa.DateTime(timezone=True), nullable=True)
