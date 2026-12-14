"""Stop the runs the retired pipeline left at its writing stage, and settle the old engine's purges.

The research pipelines (default, dataset_first, research) end at the hypothesis stage now; only
the writing pipelines still run the writing stage. A research run left at writing can never move
again, so it stops. The stage runs of the deleted experiment design engine are marked purged:
there is no engine left to purge them, and the retention sweep would queue them for ever.
"""

from alembic import op

revision = "20261213_0136"
down_revision = "20261213_0135"
branch_labels = None
depends_on = None

RESEARCH = "('default', 'dataset_first', 'research')"
ACTIVE = "('queued', 'running', 'paused', 'awaiting_review', 'budget_exceeded')"


def upgrade() -> None:
    op.execute(
        f"""
        UPDATE stage_runs SET status = 'STOPPED', finished_at = CURRENT_TIMESTAMP
        WHERE status IN ('PENDING', 'RUNNING') AND stage_key = 'writing'
          AND research_run_id IN (
              SELECT id FROM research_runs WHERE pipeline_key IN {RESEARCH}
          )
        """
    )
    op.execute(
        f"""
        UPDATE research_runs SET status = 'stopped', finished_at = CURRENT_TIMESTAMP
        WHERE status IN {ACTIVE} AND current_stage_key = 'writing'
          AND pipeline_key IN {RESEARCH}
        """
    )
    op.execute(
        """
        UPDATE stage_runs SET engine_purged_at = CURRENT_TIMESTAMP
        WHERE engine_key = 'experiment_design' AND engine_purged_at IS NULL
        """
    )


def downgrade() -> None:
    """A stopped run stays stopped and a purge is not undone."""
