"""PI model leases: a lease serves one stage run or one PI consultation.

Revision ID: 20261120_0089
Revises: 20261120_0088
Create Date: 2026-11-20
"""

import sqlalchemy as sa

from alembic import op

revision = "20261120_0089"
down_revision = "20261120_0088"
branch_labels = None
depends_on = None


def upgrade() -> None:
    with op.batch_alter_table("model_leases") as batch:
        batch.alter_column("stage_run_id", existing_type=sa.Uuid(), nullable=True)
        batch.add_column(
            sa.Column(
                "consultation_id",
                sa.Uuid(),
                sa.ForeignKey(
                    "pi_consultations.id",
                    ondelete="CASCADE",
                    name="fk_model_leases_consultation",
                ),
            )
        )
        batch.create_check_constraint(
            "ck_model_leases_owner", "(stage_run_id IS NULL) <> (consultation_id IS NULL)"
        )


def downgrade() -> None:
    op.execute("DELETE FROM model_leases WHERE stage_run_id IS NULL")
    with op.batch_alter_table("model_leases") as batch:
        batch.drop_constraint("ck_model_leases_owner", type_="check")
        batch.drop_column("consultation_id")
        batch.alter_column("stage_run_id", existing_type=sa.Uuid(), nullable=False)
