"""What is still open on a run's results (spec §19.3): the run finishes either way (§17), and this
says how much is left to look at. Findings come from review files, so a list endpoint must not
compute it per row."""

from sqlalchemy import select

from management.research.models import StageRun
from management.research.orchestrator import _open_counts
from management.research.pi.findings import ReviewUnreadable, latest_review
from management.research.pi.obligations import load as load_obligations
from management.research.schemas.runs import Quality

#: Stage runs whose review is final enough to count: it waits for, or passed, the researcher.
REVIEWED = ("COMPLETED", "ACCEPTED")


async def _open_findings(db, app_state, stage_runs) -> dict[str, int | None]:
    """Open findings by severity over the latest review of each stage run. All counts are None
    when a review cannot be read: the total is then unknown."""
    total = {"blocking": 0, "major": 0, "minor": 0}
    for stage_run in stage_runs:
        try:
            review = await latest_review(db, app_state, stage_run)
        except ReviewUnreadable:
            return {key: None for key in total}
        if review is not None:
            for severity, count in _open_counts(review).items():
                total[severity] += count
    return total


async def run_quality(db, app_state, run) -> Quality:
    """Open findings of the latest review of each accepted stage, and the obligations not yet
    controlled."""
    accepted = await db.scalars(
        select(StageRun)
        .where(StageRun.research_run_id == run.id, StageRun.status == "ACCEPTED")
        .order_by(StageRun.iteration, StageRun.created_at)
    )
    latest = {stage_run.stage_key: stage_run for stage_run in accepted}
    open_obligations = [o for o in load_obligations(run) if o.status != "controlled"]
    return Quality(
        **await _open_findings(db, app_state, latest.values()),
        obligations_open=len(open_obligations),
    )


async def stage_quality(db, app_state, run, stage_run) -> Quality | None:
    """The same for one stage run: its own latest review and the obligations aimed at its stage.
    None for a stage run that has no review to look at yet."""
    if stage_run.status not in REVIEWED:
        return None
    aimed = [
        o
        for o in load_obligations(run)
        if o.target_stage_key == stage_run.stage_key and o.status != "controlled"
    ]
    return Quality(**await _open_findings(db, app_state, [stage_run]), obligations_open=len(aimed))
