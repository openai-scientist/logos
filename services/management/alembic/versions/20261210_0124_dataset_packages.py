"""Add storage for multi-resource dataset versions.

Revision ID: 20261210_0124
Revises: 20261209_0123
"""

import sqlalchemy as sa

from alembic import op

revision = "20261210_0124"
down_revision = "20261209_0123"
branch_labels = None
depends_on = None


def upgrade():
    with op.batch_alter_table("dataset_versions") as batch:
        batch.add_column(sa.Column("layout", sa.String(16), nullable=False, server_default="file"))
        batch.add_column(sa.Column("descriptor", sa.JSON(), nullable=True))
        batch.add_column(sa.Column("package_sha256", sa.String(64), nullable=True))
        batch.create_check_constraint("ck_dataset_versions_layout", "layout IN ('file', 'package')")
    op.create_table(
        "dataset_version_resources",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column(
            "version_id",
            sa.Uuid(),
            sa.ForeignKey("dataset_versions.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("name", sa.String(255), nullable=False),
        sa.Column("path", sa.String(400), nullable=False),
        sa.Column("storage_key", sa.String(400), nullable=False),
        sa.Column("format", sa.String(32), nullable=False),
        sa.Column("mediatype", sa.String(255), nullable=True),
        sa.Column("bytes", sa.BigInteger(), nullable=False),
        sa.Column("sha256", sa.String(64), nullable=False),
        sa.Column("md5", sa.String(32), nullable=False),
        sa.Column("row_count", sa.Integer(), nullable=True),
        sa.Column("column_names", sa.JSON(), nullable=True),
        sa.Column("schema", sa.JSON(), nullable=True),
        sa.Column("role", sa.String(16), nullable=False),
        sa.Column("key", sa.String(255), nullable=True),
        sa.Column("position", sa.Integer(), nullable=False),
        sa.UniqueConstraint("version_id", "name", name="uq_dataset_version_resources_name"),
        sa.CheckConstraint(
            "role IN ('primary', 'stack', 'lookup', 'aside')",
            name="ck_dataset_version_resources_role",
        ),
    )
    op.create_index(
        "ix_dataset_version_resources_version_id", "dataset_version_resources", ["version_id"]
    )


def downgrade():
    op.drop_index("ix_dataset_version_resources_version_id", table_name="dataset_version_resources")
    op.drop_table("dataset_version_resources")
    with op.batch_alter_table("dataset_versions") as batch:
        batch.drop_constraint("ck_dataset_versions_layout", type_="check")
        batch.drop_column("package_sha256")
        batch.drop_column("descriptor")
        batch.drop_column("layout")
