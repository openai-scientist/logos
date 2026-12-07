"""Workspace agent turns in the cost ledger: source 'workspace', with no research run.

A turn of an agent in a Workspace spends tokens of the project's budget, but it belongs to no
research run, so its rows leave ``run_id`` empty.

Revision ID: 20261208_0109
Revises: 20261208_0108
Create Date: 2026-12-08
"""

import sqlalchemy as sa

from alembic import op

revision = "20261208_0109"
down_revision = "20261208_0108"
branch_labels = None
depends_on = None

SOURCES = "source IN ('stage','consultation','translation'{})"


def upgrade() -> None:
    with op.batch_alter_table("cost_entries") as batch:
        batch.drop_constraint("ck_cost_entries_source", type_="check")
        batch.create_check_constraint("ck_cost_entries_source", SOURCES.format(",'workspace'"))
        batch.alter_column("run_id", existing_type=sa.Uuid(), nullable=True)


def downgrade() -> None:
    op.execute("DELETE FROM cost_entries WHERE source = 'workspace'")
    with op.batch_alter_table("cost_entries") as batch:
        batch.alter_column("run_id", existing_type=sa.Uuid(), nullable=False)
        batch.drop_constraint("ck_cost_entries_source", type_="check")
        batch.create_check_constraint("ck_cost_entries_source", SOURCES.format(""))
