"""Workspace model leases: a lease serves one stage run, one PI consultation or one Workspace.

Revision ID: 20261209_0131
Revises: 20261209_0130
Create Date: 2026-12-09
"""

import sqlalchemy as sa

from alembic import op

revision = "20261209_0131"
down_revision = "20261209_0130"
branch_labels = None
depends_on = None

OWNER = (
    "(CASE WHEN stage_run_id IS NULL THEN 0 ELSE 1 END"
    " + CASE WHEN consultation_id IS NULL THEN 0 ELSE 1 END"
    " + CASE WHEN workspace_id IS NULL THEN 0 ELSE 1 END) = 1"
)


def upgrade() -> None:
    with op.batch_alter_table("model_leases") as batch:
        batch.add_column(
            sa.Column(
                "workspace_id",
                sa.Uuid(),
                sa.ForeignKey(
                    "workspaces.id", ondelete="CASCADE", name="fk_model_leases_workspace"
                ),
            )
        )
        batch.alter_column("research_run_id", existing_type=sa.Uuid(), nullable=True)
        batch.drop_constraint("ck_model_leases_owner", type_="check")
        batch.create_check_constraint("ck_model_leases_owner", OWNER)
        batch.create_check_constraint(
            "ck_model_leases_run", "workspace_id IS NOT NULL OR research_run_id IS NOT NULL"
        )
        batch.create_index("ix_model_leases_workspace", ["workspace_id"])


def downgrade() -> None:
    op.execute("DELETE FROM model_leases WHERE workspace_id IS NOT NULL")
    with op.batch_alter_table("model_leases") as batch:
        batch.drop_index("ix_model_leases_workspace")
        batch.drop_constraint("ck_model_leases_run", type_="check")
        batch.drop_constraint("ck_model_leases_owner", type_="check")
        batch.drop_column("workspace_id")
        batch.alter_column("research_run_id", existing_type=sa.Uuid(), nullable=False)
        batch.create_check_constraint(
            "ck_model_leases_owner", "(stage_run_id IS NULL) <> (consultation_id IS NULL)"
        )
