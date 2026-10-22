"""Project spending counts tokens, like the run budget.

`cost_entries` keeps the tokens of each entry and drops `cost_usd`; entries without tokens
(Popper totals, which reported none) are deleted, and missing token counts become 0. The
`spending.limit` project setting (USD) is dropped, so every project gets the default
`token_limit`. The downgrade restores the column empty: amounts are not recoverable.

Revision ID: 20261022_0046
Revises: 20261022_0045
Create Date: 2026-10-22
"""

import json

import sqlalchemy as sa

from alembic import op

revision = "20261022_0046"
down_revision = "20261022_0045"
branch_labels = None
depends_on = None


def _spending_settings(change) -> None:
    bind = op.get_bind()
    table = sa.table("project_settings", sa.column("project_id"), sa.column("sections", sa.JSON()))
    for project_id, raw in bind.execute(sa.select(table.c.project_id, table.c.sections)).all():
        sections = json.loads(raw) if isinstance(raw, str) else raw
        spending = (sections or {}).get("spending")
        if isinstance(spending, dict):
            changed = {**sections, "spending": change(spending)}
            if changed != sections:
                bind.execute(
                    sa.update(table)
                    .where(table.c.project_id == project_id)
                    .values(sections=changed)
                )


def upgrade() -> None:
    op.execute(
        "DELETE FROM cost_entries WHERE source = 'popper' "
        "OR (input_tokens IS NULL AND output_tokens IS NULL)"
    )
    op.execute("UPDATE cost_entries SET input_tokens = 0 WHERE input_tokens IS NULL")
    op.execute("UPDATE cost_entries SET output_tokens = 0 WHERE output_tokens IS NULL")
    with op.batch_alter_table("cost_entries") as batch:
        batch.drop_constraint("ck_cost_entries_source", type_="check")
        batch.create_check_constraint(
            "ck_cost_entries_source", "source IN ('stage','consultation')"
        )
        batch.alter_column("input_tokens", existing_type=sa.BigInteger(), nullable=False)
        batch.alter_column("output_tokens", existing_type=sa.BigInteger(), nullable=False)
        batch.drop_column("cost_usd")
    _spending_settings(lambda s: {k: v for k, v in s.items() if k not in ("limit", "token_limit")})


def downgrade() -> None:
    with op.batch_alter_table("cost_entries") as batch:
        batch.add_column(sa.Column("cost_usd", sa.Numeric(14, 6), nullable=True))
        batch.alter_column("input_tokens", existing_type=sa.BigInteger(), nullable=True)
        batch.alter_column("output_tokens", existing_type=sa.BigInteger(), nullable=True)
        batch.drop_constraint("ck_cost_entries_source", type_="check")
        batch.create_check_constraint(
            "ck_cost_entries_source", "source IN ('stage','consultation','popper')"
        )
    _spending_settings(lambda s: {k: v for k, v in s.items() if k != "token_limit"})
