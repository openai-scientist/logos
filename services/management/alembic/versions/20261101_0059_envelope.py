"""The sealed envelope: program results held per lock, and the time each lock was unsealed.

Revision ID: 20261101_0059
Revises: 20261026_0058
Create Date: 2026-11-01
"""

import sqlalchemy as sa

from alembic import op

revision = "20261101_0059"
down_revision = "20261026_0058"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "research_envelope_entries",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("research_run_id", sa.Uuid(), nullable=False),
        sa.Column("lock_id", sa.String(length=200), nullable=False),
        sa.Column("entry_id", sa.String(length=200), nullable=False),
        sa.Column("spec_hash", sa.String(length=64), nullable=False),
        sa.Column("kind", sa.String(length=16), nullable=False),
        sa.Column("job_id", sa.String(length=200), nullable=False),
        sa.Column("finished_at", sa.String(length=40), nullable=False),
        sa.Column("result", sa.JSON(), nullable=False),
        sa.Column("result_sha256", sa.String(length=64), nullable=False),
        sa.Column("received_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["research_run_id"], ["research_runs.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint(
            "research_run_id", "lock_id", "entry_id", name="uq_research_envelope_entry"
        ),
    )
    op.create_table(
        "research_envelope_unseals",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("research_run_id", sa.Uuid(), nullable=False),
        sa.Column("lock_id", sa.String(length=200), nullable=False),
        sa.Column("unsealed_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("last_confirmatory_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("approved_by", sa.String(length=8), nullable=False),
        sa.ForeignKeyConstraint(["research_run_id"], ["research_runs.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("research_run_id", "lock_id", name="uq_research_unseal_lock"),
    )


def downgrade() -> None:
    op.drop_table("research_envelope_unseals")
    op.drop_table("research_envelope_entries")
