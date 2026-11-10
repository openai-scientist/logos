"""Local runners, and dataset versions whose file stays on a runner's machine.

Revision ID: 20261026_0057
Revises: 20261026_0056
Create Date: 2026-10-26
"""

import sqlalchemy as sa

from alembic import op

revision = "20261026_0057"
down_revision = "20261026_0056"
branch_labels = None
depends_on = None


def upgrade() -> None:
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
        batch.add_column(
            sa.Column("storage", sa.String(length=16), nullable=False, server_default="platform")
        )
        batch.add_column(sa.Column("runner_id", sa.Uuid(), nullable=True))
        batch.add_column(
            sa.Column("disclosure", sa.String(length=16), nullable=False, server_default="standard")
        )
        batch.alter_column("storage_key", existing_type=sa.String(length=400), nullable=True)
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
            "ck_dataset_versions_location",
            "(storage = 'platform' AND storage_key IS NOT NULL) "
            "OR (storage = 'local' AND runner_id IS NOT NULL)",
        )


def downgrade() -> None:
    with op.batch_alter_table("dataset_versions") as batch:
        batch.drop_constraint("ck_dataset_versions_location", type_="check")
        batch.drop_constraint("ck_dataset_versions_disclosure", type_="check")
        batch.drop_constraint("ck_dataset_versions_storage", type_="check")
        batch.drop_constraint("fk_dataset_versions_runner", type_="foreignkey")
        batch.alter_column("storage_key", existing_type=sa.String(length=400), nullable=False)
        batch.drop_column("disclosure")
        batch.drop_column("runner_id")
        batch.drop_column("storage")
    op.drop_index("ix_runners_project", table_name="runners")
    op.drop_table("runners")
