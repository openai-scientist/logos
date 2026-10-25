"""Let a dataset version come from a public dataset host.

Revision ID: 20261026_0053
Revises: 20261026_0052
Create Date: 2026-10-26
"""

from alembic import op

revision = "20261026_0053"
down_revision = "20261026_0052"
branch_labels = None
depends_on = None

CONSTRAINT = "ck_dataset_versions_source_type"


def upgrade() -> None:
    with op.batch_alter_table("dataset_versions") as batch:
        batch.drop_constraint(CONSTRAINT, type_="check")
        batch.create_check_constraint(
            CONSTRAINT, "source_type IN ('upload', 'connection', 'public')"
        )


def downgrade() -> None:
    # Fails while a public version exists: those rows have no older source type to take.
    with op.batch_alter_table("dataset_versions") as batch:
        batch.drop_constraint(CONSTRAINT, type_="check")
        batch.create_check_constraint(CONSTRAINT, "source_type IN ('upload', 'connection')")
