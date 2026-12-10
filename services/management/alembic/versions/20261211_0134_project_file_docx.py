"""Allow Word documents in the project file library.

Revision ID: 20261211_0134
Revises: 20261211_0133
"""

from alembic import op

revision = "20261211_0134"
down_revision = "20261211_0133"
branch_labels = None
depends_on = None


def upgrade() -> None:
    with op.batch_alter_table("project_files") as batch:
        batch.drop_constraint("ck_project_files_kind", type_="check")
        batch.create_check_constraint(
            "ck_project_files_kind", "kind IN ('pdf', 'docx', 'csv', 'excel', 'text')"
        )


def downgrade() -> None:
    with op.batch_alter_table("project_files") as batch:
        batch.drop_constraint("ck_project_files_kind", type_="check")
        batch.create_check_constraint(
            "ck_project_files_kind", "kind IN ('pdf', 'csv', 'excel', 'text')"
        )
