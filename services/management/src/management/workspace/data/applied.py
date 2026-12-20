"""``step.applied``: one record per approved cleaning step, with what the spec asks of it (9.5).

The core's ``Step`` keeps its evidence, decision and approval; this record adds what only the
moment of approval knows: the mode it ran in, the table before and after, the impact measured
on the exploration rows and the findings the step was expected to answer. ``Verify`` reads the
findings that actually went (``actual_findings``) against these. Nothing here decides: a record
that cannot be written never undoes the approval."""

from __future__ import annotations

import logging
from typing import Any
from uuid import UUID

from management.workspace.configuration import in_use
from management.workspace.data.service import CleaningPolicy
from management.workspace.models import Workspace
from management.workspace.record import append_record, study_reads, study_writes

logger = logging.getLogger(__name__)

STEP_APPLIED = "step.applied"


async def cleaning_policy(app_state, workspace_id: UUID) -> CleaningPolicy:
    """The Workspace's ``cleaning.*`` settings now; the safe defaults when they cannot be read."""
    try:
        async with study_reads(app_state, workspace_id) as db:
            workspace = await db.get(Workspace, workspace_id)
            if workspace is None:
                return CleaningPolicy()
            return CleaningPolicy.of((await in_use(db, workspace)).values)
    except Exception:
        logger.warning("cleaning policy unreadable; the defaults hold", exc_info=True)
        return CleaningPolicy()


async def record_applied(
    app_state,
    workspace_id: UUID,
    applied: dict[str, Any] | None,
    *,
    actor_kind: str,
    actor_user_id: UUID | None,
    actor_label: str | None = None,
) -> None:
    """Write ``step.applied`` for a step that entered the clean version or was handed to the
    fold."""
    if not applied or applied.get("state") not in ("approved", "in_fold"):
        return
    try:
        async with study_writes(app_state, workspace_id) as writes:
            await append_record(
                writes,
                workspace_id,
                kind=STEP_APPLIED,
                payload=applied,
                actor_kind=actor_kind,
                actor_user_id=actor_user_id,
                actor_label=actor_label,
            )
    except Exception:
        logger.warning("could not record an applied step", exc_info=True)
