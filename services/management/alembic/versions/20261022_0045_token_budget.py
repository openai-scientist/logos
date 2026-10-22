"""One token budget: runs, stage runs and PI consultations count tokens, not USD.

Adds `research_runs.token_budget` and `tokens_used`, `stage_runs.tokens_used` and
`pi_consultations.tokens_used`. Drops `research_runs.budget_usd`, `cost_usd` and `cost_unknown`,
`stage_runs.cost_usd`, `pi_consultations.cost_usd` and the model prices. The old USD values are
not converted: every existing run gets the default budget (4,000,000) and no usage. The
`runs.budget` project setting becomes `runs.token_budget` (the old amount is dropped).
The downgrade restores the dropped columns empty; budgets and usage are not recoverable.

Revision ID: 20261022_0045
Revises: 20261022_0044
Create Date: 2026-10-22
"""

import json

import sqlalchemy as sa

from alembic import op

revision = "20261022_0045"
down_revision = "20261022_0044"
branch_labels = None
depends_on = None

DEFAULT_TOKEN_BUDGET = 4_000_000


def _runs_settings(change) -> None:
    bind = op.get_bind()
    table = sa.table("project_settings", sa.column("project_id"), sa.column("sections", sa.JSON()))
    for project_id, raw in bind.execute(sa.select(table.c.project_id, table.c.sections)).all():
        sections = json.loads(raw) if isinstance(raw, str) else raw
        runs = (sections or {}).get("runs")
        if isinstance(runs, dict):
            changed = {**sections, "runs": change(runs)}
            if changed != sections:
                bind.execute(
                    sa.update(table)
                    .where(table.c.project_id == project_id)
                    .values(sections=changed)
                )


def _to_tokens(runs: dict) -> dict:
    return {k: v for k, v in runs.items() if k not in ("budget", "token_budget")}


def _to_usd(runs: dict) -> dict:
    return {k: v for k, v in runs.items() if k != "token_budget"}


def upgrade() -> None:
    with op.batch_alter_table("research_runs") as batch:
        batch.add_column(
            sa.Column(
                "token_budget",
                sa.BigInteger(),
                nullable=False,
                server_default=str(DEFAULT_TOKEN_BUDGET),
            )
        )
        batch.add_column(
            sa.Column("tokens_used", sa.BigInteger(), nullable=False, server_default="0")
        )
        batch.drop_column("budget_usd")
        batch.drop_column("cost_usd")
        batch.drop_column("cost_unknown")
    with op.batch_alter_table("stage_runs") as batch:
        batch.add_column(
            sa.Column("tokens_used", sa.BigInteger(), nullable=False, server_default="0")
        )
        batch.drop_column("cost_usd")
    with op.batch_alter_table("pi_consultations") as batch:
        batch.add_column(
            sa.Column("tokens_used", sa.BigInteger(), nullable=False, server_default="0")
        )
        batch.drop_column("cost_usd")
    with op.batch_alter_table("model_profiles") as batch:
        batch.drop_column("input_usd_per_mtok")
        batch.drop_column("output_usd_per_mtok")
    _runs_settings(_to_tokens)


def downgrade() -> None:
    with op.batch_alter_table("model_profiles") as batch:
        batch.add_column(sa.Column("input_usd_per_mtok", sa.Numeric(12, 6), nullable=True))
        batch.add_column(sa.Column("output_usd_per_mtok", sa.Numeric(12, 6), nullable=True))
    with op.batch_alter_table("pi_consultations") as batch:
        batch.add_column(
            sa.Column("cost_usd", sa.Numeric(12, 4), nullable=False, server_default="0")
        )
        batch.drop_column("tokens_used")
    with op.batch_alter_table("stage_runs") as batch:
        batch.add_column(
            sa.Column("cost_usd", sa.Numeric(12, 4), nullable=False, server_default="0")
        )
        batch.drop_column("tokens_used")
    with op.batch_alter_table("research_runs") as batch:
        batch.add_column(
            sa.Column("budget_usd", sa.Numeric(10, 2), nullable=False, server_default="0")
        )
        batch.add_column(
            sa.Column("cost_usd", sa.Numeric(10, 4), nullable=False, server_default="0")
        )
        batch.add_column(
            sa.Column("cost_unknown", sa.Boolean(), nullable=False, server_default=sa.false())
        )
        batch.drop_column("tokens_used")
        batch.drop_column("token_budget")
    _runs_settings(_to_usd)
