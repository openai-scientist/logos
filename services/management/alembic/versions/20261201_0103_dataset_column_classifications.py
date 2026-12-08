"""Personal-data decisions per dataset column.

Revision ID: 20261201_0103
Revises: 20261124_0102
Create Date: 2026-12-01
"""

import sqlalchemy as sa

from alembic import op

revision = "20261201_0103"
down_revision = "20261124_0102"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "dataset_column_classifications",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column(
            "dataset_id",
            sa.Uuid(),
            sa.ForeignKey("datasets.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("column_name", sa.String(255), nullable=False),
        sa.Column("personal", sa.Boolean(), nullable=False),
        sa.Column(
            "decided_by_user_id",
            sa.Uuid(),
            sa.ForeignKey("users.id", ondelete="SET NULL"),
        ),
        sa.Column(
            "decided_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
        sa.UniqueConstraint("dataset_id", "column_name", name="uq_dataset_column_classifications"),
    )


def downgrade() -> None:
    op.drop_table("dataset_column_classifications")
