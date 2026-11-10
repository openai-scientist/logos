"""A run may name a second dataset version as the validation source of its dataset stage.

Revision ID: 20261102_0061
Revises: 20261102_0060
Create Date: 2026-11-02
"""

import sqlalchemy as sa

from alembic import op

revision = "20261102_0061"
down_revision = "20261102_0060"
branch_labels = None
depends_on = None


def upgrade() -> None:
    with op.batch_alter_table("research_runs") as batch:
        batch.add_column(sa.Column("validation_dataset_version_id", sa.Uuid(), nullable=True))
        batch.create_foreign_key(
            "fk_research_runs_validation_dataset_version",
            "dataset_versions",
            ["validation_dataset_version_id"],
            ["id"],
            ondelete="RESTRICT",
        )


def downgrade() -> None:
    with op.batch_alter_table("research_runs") as batch:
        batch.drop_constraint("fk_research_runs_validation_dataset_version", type_="foreignkey")
        batch.drop_column("validation_dataset_version_id")
