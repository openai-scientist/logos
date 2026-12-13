"""Retire the local node: no runner on a researcher's machine, no dataset version kept there.

Every dataset version is now a file the Platform stores (or an Intake built from one), so the
`runners` table and the version's `storage`, `runner_id` and `disclosure` columns go. The upgrade
refuses while a local version or a `strict` level is still recorded: dropping it would lose the
only record of where that file lives. The cloud worker's `cloud_worker_seen` stays.

Revision ID: 20261213_0137
Revises: 20261213_0136
Create Date: 2026-12-13
"""

import sqlalchemy as sa

from alembic import op

revision = "20261213_0137"
down_revision = "20261213_0136"
branch_labels = None
depends_on = None


def upgrade() -> None:
    bind = op.get_bind()
    local = bind.execute(
        sa.text(
            "SELECT count(*) FROM dataset_versions "
            "WHERE storage <> 'platform' OR runner_id IS NOT NULL OR disclosure <> 'standard'"
        )
    ).scalar_one()
    if local:
        raise RuntimeError(
            f"{local} dataset version(s) are kept on a local runner or at a strict level; "
            "upload their files to the Platform or remove them before this migration"
        )
    with op.batch_alter_table("dataset_versions") as batch:
        batch.drop_constraint("ck_dataset_versions_location", type_="check")
        batch.drop_constraint("ck_dataset_versions_disclosure_storage", type_="check")
        batch.drop_constraint("ck_dataset_versions_disclosure", type_="check")
        batch.drop_constraint("ck_dataset_versions_storage", type_="check")
        batch.drop_constraint("fk_dataset_versions_runner", type_="foreignkey")
        batch.drop_column("disclosure")
        batch.drop_column("runner_id")
        batch.drop_column("storage")
        batch.create_check_constraint(
            "ck_dataset_versions_location", "storage_key IS NOT NULL OR kind = 'intake'"
        )
    op.drop_index("ix_runners_project", table_name="runners")
    op.drop_table("runners")


def downgrade() -> None:
    op.create_table(
        "runners",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("project_id", sa.Uuid(), nullable=False),
        sa.Column("name", sa.String(length=160), nullable=False),
        sa.Column("token_digest", sa.String(length=64), nullable=False),
        sa.Column("created_by_user_id", sa.Uuid(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("last_seen_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("revoked_at", sa.DateTime(timezone=True), nullable=True),
        sa.ForeignKeyConstraint(["project_id"], ["projects.id"], ondelete="RESTRICT"),
        sa.ForeignKeyConstraint(["created_by_user_id"], ["users.id"], ondelete="RESTRICT"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("token_digest"),
    )
    op.create_index("ix_runners_project", "runners", ["project_id"])
    with op.batch_alter_table("dataset_versions") as batch:
        batch.drop_constraint("ck_dataset_versions_location", type_="check")
        batch.add_column(
            sa.Column("storage", sa.String(length=16), nullable=False, server_default="platform")
        )
        batch.add_column(sa.Column("runner_id", sa.Uuid(), nullable=True))
        batch.add_column(
            sa.Column("disclosure", sa.String(length=16), nullable=False, server_default="standard")
        )
        batch.create_foreign_key(
            "fk_dataset_versions_runner", "runners", ["runner_id"], ["id"], ondelete="RESTRICT"
        )
        batch.create_check_constraint(
            "ck_dataset_versions_storage", "storage IN ('platform', 'local')"
        )
        batch.create_check_constraint(
            "ck_dataset_versions_disclosure", "disclosure IN ('standard', 'strict')"
        )
        batch.create_check_constraint(
            "ck_dataset_versions_disclosure_storage",
            "disclosure = 'standard' OR storage = 'local'",
        )
        batch.create_check_constraint(
            "ck_dataset_versions_location",
            "(storage = 'platform' AND (storage_key IS NOT NULL OR kind = 'intake')) "
            "OR (storage = 'local' AND runner_id IS NOT NULL)",
        )
