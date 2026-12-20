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


async def review_waits(app_state, workspace_id: UUID) -> bool:
    """Whether the study waits on the researcher's next review round: one ran, and is stale."""
    from logos_question import phases

    from management.workspace.question import store

    async with study_reads(app_state, workspace_id) as db:
        workspace = await db.get(Workspace, workspace_id)
        record = await store.load(db, workspace)
    found = phases.critique_of(record)
    return found is not None and found.state == "done" and phases.critique_state(record) == "stale"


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
            return REVIEW_WAITS
        if settle is None:
            return None
        result = settle()
        return await result if inspect.isawaitable(result) else result

    return check
