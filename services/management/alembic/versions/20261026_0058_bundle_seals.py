"""Sealed bundles: the digest of a coding agent's code and its calibration, per seal.

Revision ID: 20261026_0058
Revises: 20261026_0057
Create Date: 2026-10-26
"""

import sqlalchemy as sa

from alembic import op

revision = "20261026_0058"
down_revision = "20261026_0057"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "research_bundle_seals",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("seal_id", sa.Uuid(), nullable=False),
        sa.Column("stage_run_id", sa.Uuid(), nullable=False),
        sa.Column("experiment_id", sa.String(length=100), nullable=False),
        sa.Column("sha256", sa.String(length=64), nullable=False),
        sa.Column("calibration", sa.JSON(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["seal_id"], ["research_seals.id"], ondelete="RESTRICT"),
        sa.ForeignKeyConstraint(["stage_run_id"], ["stage_runs.id"], ondelete="RESTRICT"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("seal_id", "experiment_id", name="uq_research_bundle_seals_experiment"),
    )


def downgrade() -> None:
    op.drop_table("research_bundle_seals")
