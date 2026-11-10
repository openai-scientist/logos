"""Dataset content hash: the hash of the data of a version, whatever its bytes.

Revision ID: 20261105_0065
Revises: 20261104_0064
Create Date: 2026-11-05
"""

import sqlalchemy as sa

from alembic import op

revision = "20261105_0065"
down_revision = "20261104_0064"
branch_labels = None
depends_on = None


def upgrade() -> None:
    with op.batch_alter_table("dataset_versions") as batch:
        batch.add_column(sa.Column("content_sha256", sa.String(length=64), nullable=True))
        batch.create_index("ix_dataset_versions_content_sha256", ["content_sha256"])


def downgrade() -> None:
    with op.batch_alter_table("dataset_versions") as batch:
        batch.drop_index("ix_dataset_versions_content_sha256")
        batch.drop_column("content_sha256")
