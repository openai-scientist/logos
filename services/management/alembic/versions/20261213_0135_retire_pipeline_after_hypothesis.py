"""Stop the runs the retired experiment design and execution stages left open.

The research run pipeline ends at the hypothesis stage: the experiment design engine is gone and
no pipeline names the execution stage. A run still at either stage can never move again, so it
stops, as a researcher's stop leaves it, and the engine work queued for the experiment design
engine is dropped. Finished runs and their artifacts stay as they are.
"""

from alembic import op

revision = "20261213_0135"
down_revision = "20261212_0134"
branch_labels = None
depends_on = None

RETIRED = "('experiment_design', 'execution')"
ACTIVE = "('queued', 'running', 'paused', 'awaiting_review', 'budget_exceeded')"


def upgrade() -> None:
    op.execute(
        f"""
        UPDATE stage_runs SET status = 'STOPPED', finished_at = CURRENT_TIMESTAMP
        WHERE status IN ('PENDING', 'RUNNING') AND stage_key IN {RETIRED}
        """
    )
    op.execute(
        f"""
        UPDATE research_runs SET status = 'stopped', finished_at = CURRENT_TIMESTAMP
        WHERE status IN {ACTIVE} AND current_stage_key IN {RETIRED}
        """
    )
    op.execute("DELETE FROM engine_commands WHERE engine_key = 'experiment_design'")
    op.execute("DELETE FROM pending_purges WHERE engine_key = 'experiment_design'")


def downgrade() -> None:
    """A stopped run stays stopped: the stages it stood at are gone."""
