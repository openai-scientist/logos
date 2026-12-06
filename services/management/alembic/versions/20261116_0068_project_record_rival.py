"""The project record keeps the rival explanations an accepted plan named, with their state.

Revision ID: 20261116_0068
Revises: 20261109_0067
Create Date: 2026-11-16
"""

from alembic import op

revision = "20261116_0068"
down_revision = "20261109_0067"
branch_labels = None
depends_on = None

KINDS = "'stage_outcome', 'test', 'decision', 'answer', 'assumption', 'finding', 'note', 'proposal'"


def upgrade() -> None:
    op.drop_constraint("ck_project_records_kind", "project_records", type_="check")
    op.create_check_constraint(
        "ck_project_records_kind", "project_records", f"kind IN ({KINDS}, 'rival')"
    )


def downgrade() -> None:
    op.execute("DELETE FROM project_records WHERE kind = 'rival'")
    op.drop_constraint("ck_project_records_kind", "project_records", type_="check")
    op.create_check_constraint("ck_project_records_kind", "project_records", f"kind IN ({KINDS})")
