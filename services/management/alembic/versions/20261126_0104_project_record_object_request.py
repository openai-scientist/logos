"""The project record keeps the objects a stage run published and the requests of the stages.

Revision ID: 20261126_0104
Revises: 20261124_0103
Create Date: 2026-11-26
"""

from alembic import op

revision = "20261126_0104"
down_revision = "20261124_0103"
branch_labels = None
depends_on = None

KINDS = (
    "'stage_outcome', 'test', 'decision', 'answer', 'assumption', 'finding', 'note', 'proposal', "
    "'rival', 'premise'"
)


def upgrade() -> None:
    op.drop_constraint("ck_project_records_kind", "project_records", type_="check")
    op.create_check_constraint(
        "ck_project_records_kind", "project_records", f"kind IN ({KINDS}, 'object', 'request')"
    )


def downgrade() -> None:
    op.execute("DELETE FROM project_records WHERE kind IN ('object', 'request')")
    op.drop_constraint("ck_project_records_kind", "project_records", type_="check")
    op.create_check_constraint("ck_project_records_kind", "project_records", f"kind IN ({KINDS})")
