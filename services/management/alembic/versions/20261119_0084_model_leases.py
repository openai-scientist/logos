"""Model leases: an engine holds a short-lived token for the model gateway, not a provider key.

Revision ID: 20261119_0084
Revises: 20261119_0083
Create Date: 2026-11-19
"""

import sqlalchemy as sa

from alembic import op

revision = "20261119_0084"
down_revision = "20261119_0083"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "model_leases",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("token_sha256", sa.String(64), nullable=False),
        sa.Column(
            "stage_run_id",
            sa.Uuid(),
            sa.ForeignKey("stage_runs.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("research_run_id", sa.Uuid(), nullable=False),
        sa.Column("project_id", sa.Uuid(), nullable=False),
        sa.Column("role", sa.String(20), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("revoked_at", sa.DateTime(timezone=True)),
        sa.Column("revoked_reason", sa.String(60)),
        sa.Column("calls", sa.BigInteger(), nullable=False, server_default="0"),
        sa.Column("input_tokens", sa.BigInteger(), nullable=False, server_default="0"),
        sa.Column("output_tokens", sa.BigInteger(), nullable=False, server_default="0"),
        sa.Column("last_used_at", sa.DateTime(timezone=True)),
        sa.UniqueConstraint("token_sha256", name="uq_model_leases_token"),
    )
    op.create_index("ix_model_leases_stage_run", "model_leases", ["stage_run_id"])


def downgrade() -> None:
    op.drop_index("ix_model_leases_stage_run", table_name="model_leases")
    op.drop_table("model_leases")
