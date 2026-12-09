"""A Workspace notice names its Workspace and what in it (a link's id), for the client to open.

Revision ID: 20261209_0116
Revises: 20261209_0115
Create Date: 2026-12-09
"""

import sqlalchemy as sa

from alembic import op

revision = "20261209_0116"
down_revision = "20261209_0115"
branch_labels = None
depends_on = None


def upgrade() -> None:
    with op.batch_alter_table("notifications") as batch:
        batch.add_column(sa.Column("workspace_id", sa.Uuid(as_uuid=True), nullable=True))
        batch.add_column(sa.Column("subject_id", sa.String(64), nullable=True))
        batch.create_foreign_key(
            "fk_notifications_workspace_id_workspaces",
            "workspaces",
            ["workspace_id"],
            ["id"],
            ondelete="CASCADE",
        )


def downgrade() -> None:
    with op.batch_alter_table("notifications") as batch:
        batch.drop_constraint("fk_notifications_workspace_id_workspaces", type_="foreignkey")
        batch.drop_column("subject_id")
        batch.drop_column("workspace_id")
