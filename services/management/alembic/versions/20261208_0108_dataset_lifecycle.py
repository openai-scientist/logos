"""The dataset lifecycle: kinds, lineage and status of a dataset version.

Every version already recorded is a raw file: it becomes ``kind = 'raw'``, ``status = 'active'``,
with no parent. Each kind is numbered on its own within its dataset.

Revision ID: 20261208_0108
Revises: 20261208_0107
Create Date: 2026-12-08
"""

import sqlalchemy as sa

from alembic import op

revision = "20261208_0108"
down_revision = "20261208_0107"
branch_labels = None
depends_on = None


def upgrade() -> None:
    with op.batch_alter_table("dataset_versions") as batch:
        batch.add_column(sa.Column("kind", sa.String(16), nullable=False, server_default="raw"))
        batch.add_column(sa.Column("parent_version_id", sa.Uuid()))
        batch.add_column(sa.Column("recipe_sha256", sa.String(64)))
        batch.add_column(sa.Column("output_sha256", sa.String(64)))
        batch.add_column(sa.Column("checks_version", sa.String(32)))
        batch.add_column(sa.Column("quality_label", sa.JSON()))
        batch.add_column(
            sa.Column("status", sa.String(16), nullable=False, server_default="active")
        )
        batch.add_column(sa.Column("status_reason", sa.Text()))
        batch.drop_constraint("uq_dataset_versions_number", type_="unique")
        batch.create_unique_constraint(
            "uq_dataset_versions_kind_number", ["dataset_id", "kind", "version_number"]
        )
        batch.create_check_constraint(
            "ck_dataset_versions_kind", "kind IN ('raw', 'intake', 'published')"
        )
        batch.create_check_constraint(
            "ck_dataset_versions_status", "status IN ('active', 'superseded', 'withdrawn')"
        )
        batch.create_check_constraint(
            "ck_dataset_versions_parent", "(kind = 'raw') = (parent_version_id IS NULL)"
        )
        batch.create_foreign_key(
            "fk_dataset_versions_parent",
            "dataset_versions",
            ["parent_version_id"],
            ["id"],
            ondelete="CASCADE",
        )
        batch.create_index("ix_dataset_versions_parent_version_id", ["parent_version_id"])
        # An intake keeps no file: its table is built again from its raw file when read.
        batch.drop_constraint("ck_dataset_versions_location", type_="check")
        batch.create_check_constraint(
            "ck_dataset_versions_location",
            "(storage = 'platform' AND (storage_key IS NOT NULL OR kind = 'intake')) "
            "OR (storage = 'local' AND runner_id IS NOT NULL)",
        )


def downgrade() -> None:
    with op.batch_alter_table("dataset_versions") as batch:
        batch.drop_index("ix_dataset_versions_parent_version_id")
        batch.drop_constraint("fk_dataset_versions_parent", type_="foreignkey")
    # Only raw files existed before: the versions this migration's kinds made go with it.
    op.execute("DELETE FROM dataset_versions WHERE kind <> 'raw'")
    with op.batch_alter_table("dataset_versions") as batch:
        batch.drop_constraint("ck_dataset_versions_location", type_="check")
        batch.create_check_constraint(
            "ck_dataset_versions_location",
            "(storage = 'platform' AND storage_key IS NOT NULL) "
            "OR (storage = 'local' AND runner_id IS NOT NULL)",
        )
        batch.drop_constraint("ck_dataset_versions_parent", type_="check")
        batch.drop_constraint("ck_dataset_versions_status", type_="check")
        batch.drop_constraint("ck_dataset_versions_kind", type_="check")
        batch.drop_constraint("uq_dataset_versions_kind_number", type_="unique")
        batch.create_unique_constraint(
            "uq_dataset_versions_number", ["dataset_id", "version_number"]
        )
        for column in (
            "status_reason",
            "status",
            "quality_label",
            "checks_version",
            "output_sha256",
            "recipe_sha256",
            "parent_version_id",
            "kind",
        ):
            batch.drop_column(column)
