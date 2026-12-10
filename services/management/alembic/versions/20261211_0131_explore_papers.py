"""Add selected paper sources and immutable paper answer payloads to Explore.

Revision ID: 20261211_0131
Revises: 20261211_0130
"""

import sqlalchemy as sa

from alembic import op

revision = "20261211_0131"
down_revision = "20261211_0130"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("project_explore_sessions", sa.Column("paper_file_ids", sa.JSON(), nullable=True))
    op.execute("UPDATE project_explore_sessions SET paper_file_ids = '[]'")
    with op.batch_alter_table("project_explore_sessions") as batch:
        batch.alter_column("paper_file_ids", nullable=False)
    with op.batch_alter_table("project_explore_steps") as batch:
        batch.drop_constraint("ck_project_explore_steps_status", type_="check")
        batch.alter_column("status", existing_type=sa.String(10), type_=sa.String(16))
        batch.alter_column("kind", existing_type=sa.String(10), type_=sa.String(20))
        batch.add_column(sa.Column("paper_answer", sa.JSON(), nullable=True))
        batch.create_check_constraint(
            "ck_project_explore_steps_status",
            "status IN ('ok', 'error', 'running', 'cancelled', 'unsupported')",
        )


def downgrade() -> None:
    with op.batch_alter_table("project_explore_steps") as batch:
        batch.drop_constraint("ck_project_explore_steps_status", type_="check")
        batch.drop_column("paper_answer")
        batch.alter_column("status", existing_type=sa.String(16), type_=sa.String(10))
        batch.alter_column("kind", existing_type=sa.String(20), type_=sa.String(10))
        batch.create_check_constraint(
            "ck_project_explore_steps_status", "status IN ('ok', 'error', 'running', 'cancelled')"
        )
    op.drop_column("project_explore_sessions", "paper_file_ids")
