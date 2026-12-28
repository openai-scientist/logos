"""The independent review of a data Workspace as the platform's review tools read and answer it
(``final_review``, ``kinds.ReviewOf``); the review itself is ``critic``."""

from __future__ import annotations

from typing import Any
from uuid import UUID

from logos_agent import Refused

from management.workspace.data import critic
from management.workspace.final_review import ASKED
from management.workspace.models import Workspace
from management.workspace.record import Actor

#: how the assistant of a data Workspace weighs the review
READ_FINDINGS = (
    f"{ASKED} Those of not_supported came without evidence that "
    "holds: nothing to recheck, and no reason to change the work. That no document confirms a "
    "correction is a limitation, not a proof against it. Undo or replace an approved step only on "
    "a new measurement or a fact that goes against it, and say which; otherwise it stands and the "
    "doubt travels as a limitation."
)


async def report(db, workspace: Workspace) -> dict[str, Any] | None:
    """The latest review: its id, version, state and the findings still open; None before any."""
    found = await critic.latest(db, workspace)
    asked = {p.index for p in critic.points((found or {}).get("critique") or {}) if p.asks}
    return (
        None
        if found is None
        else {
            "review_id": found["object_id"],
            "version": found["version"],
            "state": found["state"],
            # each with the number record_finding_recheck takes
            "findings": [
                {"index": index, "asks": index in asked, **item}
                for index, item in enumerate(found["critique"].get("disagreements", []))
                if item["status"] == critic.OPEN
            ],
            # said, never as work: a live agent undid a right repair on one of these
            "not_supported": [
                {"text": item["text"], "why": item.get("reason") or item["status"]}
                for item in found["critique"].get("disagreements", [])
                if item["status"] != critic.OPEN
            ],
            "how_to_read": READ_FINDINGS,
        }
    )


async def perform(app_state, workspace: Workspace, user_id: UUID) -> dict[str, Any]:
    return await critic.critique(app_state, workspace.id, user_id)


def task(app_state, workspace_id: UUID):
    """The review code started that runs now, or None."""
    return critic.critics_of(app_state).tasks.get(workspace_id)


async def recheck(
    context,
    actor: Actor,
    workspace: Workspace,
    review_id: str,
    version: int,
    index: int,
    verdict: str,
    evidence: list[str],
    reason: str,
    needs: str,
) -> dict[str, Any]:
    """Record the recheck of one finding; the review's version after it."""
    app_state = context.app_state
    rows = await critic._runs(app_state, context.workspace_id)
    checked = await critic._work_on(
        context,
        actor,
        lambda record: critic._evidence(record, rows, evidence, ("assistant", "library")),
    )
    if not checked:
        given = {
            i: await critic._work_on(
                context, actor,
                lambda record, i=i: critic._evidence(
                    record, rows, [i], ("assistant", "library")
                ),
            )
            for i in evidence
        }  # fmt: skip
        unfit = ", ".join(i for i, ok in given.items() if not ok)
        raise Refused(
            f"not usable as evidence: {unfit}. A run of the reviewer is its own side "
            "of the point: run the check yourself, or cite a finding, a step or a "
            "source of this Workspace"
        )
    made = await critic.resolve(
        app_state,
        workspace,
        context.user_id,
        index,
        {"confirmed": "critic", "dismissed": "assistant", "fixed": "fixed"}[verdict],
        reason,
        evidence=evidence,
        expected=(review_id, version),
        needs=needs,
        by_agent=actor.label,
    )
    return {"version": made["version"]}
