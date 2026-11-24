"""Credits: the cost ledger is valued in credits; projects get a budget account and allocations.

Existing ledger rows are valued at the default rate (one credit per token), rate card version 0.

Revision ID: 20261119_0082
Revises: 20261119_0081
Create Date: 2026-11-19
"""

import sqlalchemy as sa

from alembic import op

revision = "20261119_0082"
down_revision = "20261119_0081"
branch_labels = None
depends_on = None


def _ledger_guard(on: bool) -> None:
    """The ledger refuses changes on Postgres; the backfill below is the one sanctioned one."""
    if op.get_bind().dialect.name == "postgresql":
        verb = "ENABLE" if on else "DISABLE"
        op.execute(f"ALTER TABLE cost_entries {verb} TRIGGER cost_entries_append_only")


def upgrade() -> None:
    with op.batch_alter_table("cost_entries") as batch:
        batch.add_column(sa.Column("credits", sa.BigInteger(), nullable=False, server_default="0"))
        batch.add_column(
            sa.Column("rate_card_version", sa.Integer(), nullable=False, server_default="0")
        )
    _ledger_guard(False)
    op.execute("UPDATE cost_entries SET credits = input_tokens + output_tokens")
    _ledger_guard(True)
    op.create_table(
        "budget_accounts",
        sa.Column("project_id", sa.Uuid(), primary_key=True),
        sa.Column("state", sa.String(20), nullable=False),
        sa.Column("frozen_at", sa.DateTime(timezone=True)),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint(
            "state IN ('open', 'frozen', 'closed')", name="ck_budget_accounts_state"
        ),
    )
    op.create_table(
        "budget_allocations",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("project_id", sa.Uuid(), nullable=False, index=True),
        sa.Column("amount", sa.BigInteger(), nullable=False),
        sa.Column("reason", sa.Text()),
        sa.Column("approval_request_id", sa.Uuid()),
        sa.Column("created_by_user_id", sa.Uuid(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )


def downgrade() -> None:
    op.drop_table("budget_allocations")
    op.drop_table("budget_accounts")
    with op.batch_alter_table("cost_entries") as batch:
        batch.drop_column("rate_card_version")
        batch.drop_column("credits")
