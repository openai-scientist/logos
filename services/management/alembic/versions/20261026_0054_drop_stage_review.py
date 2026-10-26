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
FAILURE = (
    '{"code":"stage_review_removed",'
    '"message":"The review step was removed; ask the PI again"}'
)
KINDS = "'charter','gate_question','gate_review','stage_outcome','failure','close'"


def upgrade() -> None:
    # A completed stage got only a stage review while the Critic was on, and the stage outcome
    # was asked after it. An open review becomes a failed stage outcome, so that auto mode asks
    # the PI again and light mode shows the researcher a failed consultation to retry. A stage
    # that already has a stage outcome keeps it, and its open review is deleted below.
    op.execute(
        f"""
        UPDATE pi_consultations
        SET kind = 'stage_outcome', status = 'failed', resolved_at = CURRENT_TIMESTAMP,
            failure = '{FAILURE}'
        WHERE kind = 'stage_review' AND status IN ('queued', 'sent') AND stage_run_id IS NOT NULL
          AND NOT EXISTS (
            SELECT 1 FROM pi_consultations AS outcome
            WHERE outcome.kind = 'stage_outcome'
              AND outcome.stage_run_id = pi_consultations.stage_run_id
          )
        """
    )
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
