"""Allow plain text (.txt, .md) as a kind of project file.

Revision ID: 20261122_0101
Revises: 20261122_0100
Create Date: 2026-11-22
"""

from alembic import op

revision = "20261122_0101"
down_revision = "20261122_0100"
branch_labels = None
depends_on = None

KINDS = "kind IN ({})"


def upgrade() -> None:
    with op.batch_alter_table("project_files") as batch:
        batch.drop_constraint("ck_project_files_kind", type_="check")
        batch.create_check_constraint(
            "ck_project_files_kind", KINDS.format("'pdf', 'csv', 'excel', 'text'")
        )


def downgrade() -> None:
    op.execute("DELETE FROM project_files WHERE kind = 'text'")
    with op.batch_alter_table("project_files") as batch:
        batch.drop_constraint("ck_project_files_kind", type_="check")
        batch.create_check_constraint(
            "ck_project_files_kind", KINDS.format("'pdf', 'csv', 'excel'")
        )
