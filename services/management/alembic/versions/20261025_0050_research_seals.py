"""Add `research_seals`, what a run fixed before any confirmatory number was computed.

Revision ID: 20261025_0050
Revises: 20261025_0049
Create Date: 2026-10-25
"""

import sqlalchemy as sa

from alembic import op

revision = "20261025_0050"
down_revision = "20261025_0049"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "research_seals",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("research_run_id", sa.Uuid(), nullable=False),
        sa.Column("stage_key", sa.String(length=100), nullable=False),
        sa.Column("plan_sha256", sa.String(length=64), nullable=False),
        sa.Column("spec_sha256", sa.String(length=64), nullable=False),
        sa.Column("case_version", sa.Integer(), nullable=False),
        sa.Column("dataset_version_id", sa.Uuid(), nullable=False),
        sa.Column("snapshot_sha256", sa.String(length=64), nullable=False),
        sa.Column("card_sha256", sa.String(length=64), nullable=False),
        sa.Column("split_mask_sha256", sa.String(length=64), nullable=True),
        sa.Column("confirmatory", sa.Boolean(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["research_run_id"], ["research_runs.id"], ondelete="RESTRICT"),
        sa.ForeignKeyConstraint(
            ["dataset_version_id"], ["dataset_versions.id"], ondelete="RESTRICT"
        ),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_research_seals_run", "research_seals", ["research_run_id", "created_at"])


def downgrade() -> None:
    op.drop_index("ix_research_seals_run", table_name="research_seals")
    op.drop_table("research_seals")
