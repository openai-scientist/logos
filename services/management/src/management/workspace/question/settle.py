"""The question agent's settle hook while another review round is the researcher's to start.

A question's review runs once (``final_review.ONCE``): when what it read changed after it, only
the researcher starts another round. Telling the agent to go on (``phases.GO_ON``) then has it
retry the refused review and restate the same wait, turn after turn; it is told once to end the
turn instead."""

from __future__ import annotations

import inspect
import logging
from uuid import UUID

from management.workspace.models import Workspace
from management.workspace.record import study_reads

log = logging.getLogger(__name__)

REVIEW_WAITS = (
    "The independent review ran once and what it read has changed since; only the researcher "
    "starts another round, with Re-run critique in the Critique screen. Do not retry "
    "run_final_review or ask the researcher whether to review again: say in one short message "
    "that the review is out of date and waits on Re-run critique, then end the turn."
)

ROUNDS_SPENT = (
    "The review rounds of this Run are spent and what the last review read has changed since: no "
    "review runs again. Do not call run_final_review. For each finding of the last review that a "
    "change since repaired, record it as fixed with record_finding_recheck, citing the evidence "
    "(the id of the new or revised hypothesis when it is the repair). Then say in one short "
    "message that the researcher completes the run with a summary of the fixes, or starts a new "
    "run when a change repairs no finding, and end the turn."
)


async def review_waits(app_state, workspace_id: UUID) -> str | None:
    """What the agent is told while the study waits on the researcher: a review ran and is stale,
    and either another round is the researcher's to start or no round is left; None otherwise."""
    from logos_question import phases

    from management.workspace import final_review
    from management.workspace.question import store

    async with study_reads(app_state, workspace_id) as db:
        workspace = await db.get(Workspace, workspace_id)
        record = await store.load(db, workspace)
        found = phases.critique_of(record)
        if found is None or found.state != "done" or phases.critique_state(record) != "stale":
            return None
        rounds = await final_review.rounds_of(app_state, db, workspace_id)
    spent = rounds is not None and rounds["used"] >= rounds["max"]
    return ROUNDS_SPENT if spent else REVIEW_WAITS


def waiting_on_review(app_state, workspace_id: UUID, settle=None):
    """Wrap ``settle``: while the review waits on the researcher, say so once, then let the turn
    end; otherwise defer to ``settle``."""
    told = False

    async def check() -> str | None:
        nonlocal told
        try:
            waits = await review_waits(app_state, workspace_id)
        except Exception:  # a hook that cannot read the record must not break the turn
            log.warning("review wait check failed for workspace %s", workspace_id, exc_info=True)
            waits = False
        if waits:
            if told:
                return None
            told = True
            return waits if isinstance(waits, str) else REVIEW_WAITS
        if settle is None:
            return None
        result = settle()
        return await result if inspect.isawaitable(result) else result

    return check
