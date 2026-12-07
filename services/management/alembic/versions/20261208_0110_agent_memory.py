"""The conversation the agent of a Workspace remembers: the tables of the SDK's SQLAlchemySession.

One row of ``agent_memory_sessions`` per agent session of a Workspace (its id), its items in
``agent_memory_items``, as ``agents.extensions.memory.SQLAlchemySession`` reads and writes them
(named so as not to meet ``agent_sessions``).

Revision ID: 20261208_0110
Revises: 20261208_0109
Create Date: 2026-12-08
"""

import sqlalchemy as sa

from alembic import op

revision = "20261208_0110"
down_revision = "20261208_0109"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "agent_memory_sessions",
        sa.Column("session_id", sa.String(), primary_key=True),
        sa.Column(
            "created_at", sa.TIMESTAMP(), server_default=sa.text("CURRENT_TIMESTAMP"),
            nullable=False,
        ),
        sa.Column(
            "updated_at", sa.TIMESTAMP(), server_default=sa.text("CURRENT_TIMESTAMP"),
            nullable=False,
        ),
    )  # fmt: skip
    op.create_table(
        "agent_memory_items",
        sa.Column("id", sa.Integer(), primary_key=True, autoincrement=True),
        sa.Column(
            "session_id",
            sa.String(),
            sa.ForeignKey("agent_memory_sessions.session_id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("message_data", sa.Text(), nullable=False),
        sa.Column(
            "created_at", sa.TIMESTAMP(), server_default=sa.text("CURRENT_TIMESTAMP"),
            nullable=False,
        ),
    )  # fmt: skip
    op.create_index("idx_agent_memory_items_session_id", "agent_memory_items", ["session_id", "id"])


def downgrade() -> None:
    op.drop_index("idx_agent_memory_items_session_id", table_name="agent_memory_items")
    op.drop_table("agent_memory_items")
    op.drop_table("agent_memory_sessions")
