"""Bind design assistant sessions to a design and saved plan revision."""

import sqlalchemy as sa

from alembic import op

revision = "20261212_0134"
down_revision = "20261210_0133"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("agent_sessions", sa.Column("design_id", sa.String(64)))
    op.add_column("agent_sessions", sa.Column("design_step", sa.String(10)))
    op.add_column("agent_sessions", sa.Column("design_base_seq", sa.BigInteger()))
    op.create_index(
        "ix_agent_sessions_design_owner",
        "agent_sessions",
        ["workspace_id", "created_by", "design_id"],
    )


def downgrade() -> None:
    op.drop_index("ix_agent_sessions_design_owner", table_name="agent_sessions")
    with op.batch_alter_table("agent_sessions") as batch:
        batch.drop_column("design_base_seq")
        batch.drop_column("design_step")
        batch.drop_column("design_id")
