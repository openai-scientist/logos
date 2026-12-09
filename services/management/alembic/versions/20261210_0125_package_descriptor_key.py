"""Point package versions to their immutable descriptor.

Revision ID: 20261210_0125
Revises: 20261210_0124
"""

import sqlalchemy as sa

from alembic import op

revision = "20261210_0125"
down_revision = "20261210_0124"
branch_labels = None
depends_on = None


def upgrade():
    op.add_column("dataset_versions", sa.Column("descriptor_key", sa.String(400), nullable=True))


def downgrade():
    op.drop_column("dataset_versions", "descriptor_key")
