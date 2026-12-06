"""Record each command the gateway sends to an engine and what is known of its outcome.

Revision ID: 20261119_0071
Revises: 20261119_0070
Create Date: 2026-11-19
"""

import sqlalchemy as sa

from alembic import op

revision = "20261119_0071"
down_revision = "20261119_0070"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "engine_commands",
        sa.Column("id", sa.String(200), primary_key=True),
        sa.Column("kind", sa.String(20), nullable=False),
        sa.Column("engine_key", sa.String(100), nullable=False),
        sa.Column("stage_run_id", sa.Uuid()),
        sa.Column("engine_run_id", sa.String(200)),
        sa.Column("payload_sha256", sa.String(64), nullable=False),
        sa.Column("state", sa.String(20), nullable=False),
        sa.Column("attempts", sa.Integer(), nullable=False),
        sa.Column("outcome_code", sa.String(100)),
        sa.Column("first_sent_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("last_sent_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("settled_at", sa.DateTime(timezone=True)),
        sa.CheckConstraint(
            "kind IN ('create', 'answer', 'pause', 'resume', 'finish', 'cancel', 'delete')",
            name="ck_engine_commands_kind",
        ),
        sa.CheckConstraint(
            "state IN ('sent', 'applied', 'rejected', 'unknown')",
            name="ck_engine_commands_state",
        ),
    )
    op.create_index("ix_engine_commands_stage", "engine_commands", ["stage_run_id", "kind"])


def downgrade() -> None:
    op.drop_index("ix_engine_commands_stage", table_name="engine_commands")
    op.drop_table("engine_commands")
