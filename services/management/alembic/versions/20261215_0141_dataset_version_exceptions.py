"""What an original holds that a plain UTF-8 table would not, and the columns whose values read
as personal, kept on its version; the sheet of a workbook an Intake is the table of, so each
sheet of one original has its own Intake.

Revision ID: 20261215_0141
Revises: 20261215_0140
"""

import sqlalchemy as sa

from alembic import op

revision = "20261215_0141"
down_revision = "20261215_0140"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("dataset_versions", sa.Column("exceptions", sa.JSON(), nullable=True))
    op.add_column("dataset_versions", sa.Column("personal_values", sa.JSON(), nullable=True))
    with op.batch_alter_table("dataset_versions") as batch:
        batch.add_column(sa.Column("sheet", sa.String(255), nullable=False, server_default=""))
        batch.drop_constraint("uq_dataset_versions_kind_number", type_="unique")
        batch.create_unique_constraint(
            "uq_dataset_versions_kind_number", ["dataset_id", "kind", "version_number", "sheet"]
        )


def downgrade() -> None:
    with op.batch_alter_table("dataset_versions") as batch:
        batch.drop_constraint("uq_dataset_versions_kind_number", type_="unique")
        batch.create_unique_constraint(
            "uq_dataset_versions_kind_number", ["dataset_id", "kind", "version_number"]
        )
        batch.drop_column("sheet")
    op.drop_column("dataset_versions", "personal_values")
    op.drop_column("dataset_versions", "exceptions")
