"""Who used the tokens, the tokens Explore uses, and the ceiling an administrator sets.

Revision ID: 20261229_0154
Revises: 20261228_0153
Create Date: 2026-12-29
"""

import sqlalchemy as sa

from alembic import op

revision = "20261229_0154"
down_revision = "20261228_0153"
branch_labels = None
depends_on = None

# Copied, not imported: a migration keeps the SQL it ran even when the code moves on.
OLD_SOURCES = "'stage','consultation','translation','workspace'"
NAME = "ck_cost_entries_source"


def _sources(allowed: str) -> None:
    with op.batch_alter_table("cost_entries") as batch:
        batch.drop_constraint(NAME, type_="check")
        batch.create_check_constraint(NAME, f"source IN ({allowed})")


def upgrade() -> None:
    # Empty for what was used before: nobody wrote down whose it was.
    op.add_column("cost_entries", sa.Column("user_id", sa.Uuid()))
    _sources(f"{OLD_SOURCES},'explore'")
    op.add_column("projects", sa.Column("token_ceiling", sa.BigInteger()))


def downgrade() -> None:
    with op.batch_alter_table("projects") as batch:
        batch.drop_column("token_ceiling")
    # The tokens were used: they stay counted, under the source the old release knows.
    op.execute("UPDATE cost_entries SET source = 'workspace' WHERE source = 'explore'")
    _sources(OLD_SOURCES)
    with op.batch_alter_table("cost_entries") as batch:
        batch.drop_column("user_id")
