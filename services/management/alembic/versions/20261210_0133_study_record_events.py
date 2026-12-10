"""The Study Record's research events carry what event sourcing needs: the version of their
schema, the request or agent turn that caused the chain (correlation) and the record that caused
this one (causation).

Revision ID: 20261210_0133
Revises: 20261209_0132
Create Date: 2026-12-10
"""

import sqlalchemy as sa

from alembic import op

revision = "20261210_0133"
down_revision = "20261209_0132"
branch_labels = None
depends_on = None


def upgrade() -> None:
    with op.batch_alter_table("study_records") as batch:
        batch.add_column(
            sa.Column("schema_version", sa.Integer(), nullable=False, server_default="1")
        )
        batch.add_column(sa.Column("correlation_id", sa.String(64), nullable=True))
        batch.add_column(sa.Column("causation_id", sa.Uuid(), nullable=True))
    op.create_index("ix_study_records_correlation", "study_records", ["correlation_id"])


def downgrade() -> None:
    op.drop_index("ix_study_records_correlation", table_name="study_records")
    with op.batch_alter_table("study_records") as batch:
        batch.drop_column("causation_id")
        batch.drop_column("correlation_id")
        batch.drop_column("schema_version")
