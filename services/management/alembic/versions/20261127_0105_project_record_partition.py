"""The project record keeps the partition ledger: which part of a file's rows a lock fixed and an
unseal opened.

Revision ID: 20261127_0105
Revises: 20261126_0104
Create Date: 2026-11-27
"""

from alembic import op

revision = "20261127_0105"
down_revision = "20261126_0104"
branch_labels = None
depends_on = None

KINDS = (
    "'stage_outcome', 'test', 'decision', 'answer', 'assumption', 'finding', 'note', 'proposal', "
    "'rival', 'premise', 'object', 'request'"
)


def upgrade() -> None:
    op.drop_constraint("ck_project_records_kind", "project_records", type_="check")
    op.create_check_constraint(
        "ck_project_records_kind", "project_records", f"kind IN ({KINDS}, 'partition')"
    )


def downgrade() -> None:
    op.execute("DELETE FROM project_records WHERE kind = 'partition'")
    op.drop_constraint("ck_project_records_kind", "project_records", type_="check")
    op.create_check_constraint("ck_project_records_kind", "project_records", f"kind IN ({KINDS})")
