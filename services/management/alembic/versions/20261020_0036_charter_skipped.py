"""Allow `charter_status = 'skipped'` (an auto run goes on after the charter failed twice).

Revision ID: 20261020_0036
Revises: 20261020_0035
Create Date: 2026-10-20
"""

from alembic import op

revision = "20261020_0036"
down_revision = "20261020_0035"
branch_labels = None
depends_on = None

CONSTRAINT = "ck_research_runs_charter_status"
OLD = "charter_status IN ('none','pending','settled')"
NEW = "charter_status IN ('none','pending','settled','skipped')"


def _swap(check: str) -> None:
    with op.batch_alter_table("research_runs") as batch:
        batch.drop_constraint(CONSTRAINT, type_="check")
        batch.create_check_constraint(CONSTRAINT, check)


def upgrade() -> None:
    _swap(NEW)


def downgrade() -> None:
    op.execute("UPDATE research_runs SET charter_status = 'none' WHERE charter_status = 'skipped'")
    _swap(OLD)
