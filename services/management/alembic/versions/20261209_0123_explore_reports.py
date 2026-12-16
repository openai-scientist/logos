"""Add reports and insights to project explore steps.

Revision ID: 20261209_0123
Revises: 20261209_0122
"""

import sqlalchemy as sa

from alembic import op

revision = "20261209_0123"
down_revision = "20261209_0122"
branch_labels = None
depends_on = None


def upgrade():
    with op.batch_alter_table("project_explore_steps") as batch:
        batch.drop_constraint("ck_project_explore_steps_status", type_="check")
        batch.alter_column("status", existing_type=sa.String(8), type_=sa.String(10))
        batch.create_check_constraint(
            "ck_project_explore_steps_status", "status IN ('ok', 'error', 'running', 'cancelled')"
        )
        batch.add_column(sa.Column("kind", sa.String(10), nullable=False, server_default="answer"))
        batch.add_column(sa.Column("progress", sa.JSON(), nullable=True))
        batch.add_column(sa.Column("report", sa.JSON(), nullable=True))
        batch.add_column(sa.Column("insight", sa.JSON(), nullable=True))


def downgrade():
    op.execute(
        "UPDATE project_explore_steps SET status = 'error' WHERE status IN ('running', 'cancelled')"
    )
    with op.batch_alter_table("project_explore_steps") as batch:
        batch.drop_column("insight")
        batch.drop_column("report")
        batch.drop_column("progress")
        batch.drop_column("kind")
        batch.drop_constraint("ck_project_explore_steps_status", type_="check")
        batch.alter_column("status", existing_type=sa.String(10), type_=sa.String(8))
        batch.create_check_constraint(
            "ck_project_explore_steps_status", "status IN ('ok', 'error')"
        )
