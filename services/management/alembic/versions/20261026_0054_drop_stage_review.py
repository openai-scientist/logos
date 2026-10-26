"""Remove the Critic's stage review consultations.

Revision ID: 20261026_0054
Revises: 20261026_0053
Create Date: 2026-10-26
"""

from alembic import op

revision = "20261026_0054"
down_revision = "20261026_0053"
branch_labels = None
depends_on = None

CONSTRAINT = "ck_pi_consultations_kind"
KINDS = "'charter','gate_question','gate_review','stage_outcome','failure','close'"


def upgrade() -> None:
    # pi_notes.consultation_id is ON DELETE SET NULL: the notes stay, without the link.
    op.execute("DELETE FROM pi_consultations WHERE kind = 'stage_review'")
    with op.batch_alter_table("pi_consultations") as batch:
        batch.drop_constraint(CONSTRAINT, type_="check")
        batch.create_check_constraint(CONSTRAINT, f"kind IN ({KINDS})")


def downgrade() -> None:
    # The deleted stage review rows are not restored.
    with op.batch_alter_table("pi_consultations") as batch:
        batch.drop_constraint(CONSTRAINT, type_="check")
        batch.create_check_constraint(CONSTRAINT, f"kind IN ({KINDS},'stage_review')")
