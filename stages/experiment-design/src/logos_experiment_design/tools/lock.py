"""lock_plan: pin the plan, its programs and golden outputs. Only the researcher locks."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from logos_engine import Tool
from logos_engine.context import RunContext
from logos_engine.harness import Actor, HarnessTool, Workspace, current_workspace
from pydantic import BaseModel

from logos_experiment_design import items
from logos_experiment_design.plan import assemble, lock_for
from logos_experiment_design.tools.common import first, refuse
from logos_experiment_design.tools.prior import prior_pending
from logos_experiment_design.workspace import put

LOCK_PLAN = "experiment_design.lock_plan"
#: The call runs only when the researcher approved it, so the approving actor is the researcher.
LOCKED_BY = "researcher"


class LockArgs(BaseModel):
    pass


def lock_refusal(ws: Workspace) -> str | None:
    """Why the plan cannot be locked yet: another item is not met, code found a problem with the
    figure slots, the renders or the rehearsal, or the researcher has not yet been asked what they
    have already seen of the data."""
    if ws.get("lock") is not None:
        return "the plan is locked already"
    if others := items.unmet(ws):
        return "these items are not met: " + first(others)
    if found := items.build_problems(ws):
        return first(found)
    return prior_pending(ws)


def _lock(ctx: RunContext, args: LockArgs) -> dict[str, Any]:
    ws = current_workspace()
    if reason := lock_refusal(ws):
        return refuse(reason)
    plan = assemble(ws)
    lock = lock_for(ws, plan, LOCKED_BY, datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"))
    put(ws, "lock_renders", items.render_hashes(ws), Actor.code)
    put(ws, "lock", lock.model_dump(mode="json"), Actor.agent)
    return {"ok": True, "spec_hash": lock.spec_hash}


def lock_tools() -> list[HarnessTool]:
    return [
        HarnessTool(
            Tool(
                "lock_plan",
                "Lock the plan once every other item is met. Code builds the figure slots, the "
                "renders and the paper rehearsal and checks them; then the lock pins the plan, "
                "the programs and the golden outputs. The researcher approves the call.",
                LockArgs,
                _lock,
                mutates=True,
            ),
            LOCK_PLAN,
        )
    ]
