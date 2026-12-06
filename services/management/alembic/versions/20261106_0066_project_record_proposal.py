"""The project record keeps the next research proposals code builds at a run close.

Revision ID: 20261106_0066
Revises: 20261105_0065
Create Date: 2026-11-06
"""

from alembic import op

revision = "20261106_0066"
down_revision = "20261105_0065"
branch_labels = None
depends_on = None

KINDS = "'stage_outcome', 'test', 'decision', 'answer', 'assumption', 'finding', 'note'"


def upgrade() -> None:
    op.drop_constraint("ck_project_records_kind", "project_records", type_="check")
    op.create_check_constraint(
        "ck_project_records_kind", "project_records", f"kind IN ({KINDS}, 'proposal')"
    )


def downgrade() -> None:
    op.execute("DELETE FROM project_records WHERE kind = 'proposal'")
    op.drop_constraint("ck_project_records_kind", "project_records", type_="check")
    op.create_check_constraint("ck_project_records_kind", "project_records", f"kind IN ({KINDS})")
