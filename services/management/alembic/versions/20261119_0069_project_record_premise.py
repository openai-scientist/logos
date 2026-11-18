"""The project record keeps each premise the researcher settled on a dataset file.

Revision ID: 20261119_0069
Revises: 20261116_0068
Create Date: 2026-11-19
"""

from alembic import op

revision = "20261119_0069"
down_revision = "20261116_0068"
branch_labels = None
depends_on = None

KINDS = (
    "'stage_outcome', 'test', 'decision', 'answer', 'assumption', 'finding', 'note', 'proposal', "
    "'rival'"
)


def upgrade() -> None:
    op.drop_constraint("ck_project_records_kind", "project_records", type_="check")
    op.create_check_constraint(
        "ck_project_records_kind", "project_records", f"kind IN ({KINDS}, 'premise')"
    )


def downgrade() -> None:
    op.execute("DELETE FROM project_records WHERE kind = 'premise'")
    op.drop_constraint("ck_project_records_kind", "project_records", type_="check")
    op.create_check_constraint("ck_project_records_kind", "project_records", f"kind IN ({KINDS})")
