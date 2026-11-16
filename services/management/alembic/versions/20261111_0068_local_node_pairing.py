"""Local Node pairing codes, node keys, signed releases and release review.

Revision ID: 20261111_0068
Revises: 20261109_0067
Create Date: 2026-11-11
"""

import sqlalchemy as sa

from alembic import op

revision = "20261111_0068"
down_revision = "20261109_0067"
branch_labels = None
depends_on = None


def upgrade() -> None:
    with op.batch_alter_table("runners") as batch:
        batch.add_column(sa.Column("public_key", sa.String(length=64), nullable=True))
        batch.add_column(sa.Column("node_id", sa.String(length=64), nullable=True))
        batch.add_column(sa.Column("node_version", sa.String(length=64), nullable=True))
        batch.add_column(sa.Column("ledger_base_hash", sa.String(length=64), nullable=True))
        batch.add_column(sa.Column("ledger_base_sequence", sa.Integer(), nullable=True))
    with op.batch_alter_table("runner_jobs") as batch:
        batch.add_column(sa.Column("review_state", sa.String(length=16), nullable=True))
    op.create_table(
        "runner_pairing_codes",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("project_id", sa.Uuid(), nullable=False),
        sa.Column("name", sa.String(length=160), nullable=False),
        sa.Column("code_digest", sa.String(length=64), nullable=False),
        sa.Column("created_by_user_id", sa.Uuid(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("used_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("runner_id", sa.Uuid(), nullable=True),
        sa.ForeignKeyConstraint(["project_id"], ["projects.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["created_by_user_id"], ["users.id"], ondelete="RESTRICT"),
        sa.ForeignKeyConstraint(["runner_id"], ["runners.id"], ondelete="SET NULL"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("code_digest"),
    )
    op.create_index("ix_runner_pairing_codes_project", "runner_pairing_codes", ["project_id"])
    op.create_table(
        "runner_releases",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("runner_id", sa.Uuid(), nullable=False),
        sa.Column("job_id", sa.Uuid(), nullable=False),
        sa.Column("release_id", sa.String(length=64), nullable=False),
        sa.Column("sequence", sa.Integer(), nullable=False),
        sa.Column("entry_hash", sa.String(length=64), nullable=False),
        sa.Column("previous_hash", sa.String(length=64), nullable=False),
        sa.Column("dataset_version_id", sa.Uuid(), nullable=False),
        sa.Column("snapshot_sha256", sa.String(length=64), nullable=False),
        sa.Column("result", sa.JSON(), nullable=False),
        sa.Column("receipt", sa.JSON(), nullable=False),
        sa.Column("received_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["runner_id"], ["runners.id"], ondelete="RESTRICT"),
        sa.ForeignKeyConstraint(["job_id"], ["runner_jobs.id"], ondelete="RESTRICT"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("release_id"),
    )
    op.create_index(
        "ix_runner_releases_runner_sequence",
        "runner_releases",
        ["runner_id", "sequence"],
        unique=True,
    )


def downgrade() -> None:
    op.drop_index("ix_runner_releases_runner_sequence", table_name="runner_releases")
    op.drop_table("runner_releases")
    op.drop_index("ix_runner_pairing_codes_project", table_name="runner_pairing_codes")
    op.drop_table("runner_pairing_codes")
    with op.batch_alter_table("runner_jobs") as batch:
        batch.drop_column("review_state")
    with op.batch_alter_table("runners") as batch:
        batch.drop_column("ledger_base_sequence")
        batch.drop_column("ledger_base_hash")
        batch.drop_column("node_version")
        batch.drop_column("node_id")
        batch.drop_column("public_key")
