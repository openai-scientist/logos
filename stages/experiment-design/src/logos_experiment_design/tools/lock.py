"""lock_plan: pin the plan, its programs and golden outputs. Only the researcher locks."""

from __future__ import annotations

import re
from datetime import UTC, datetime
from typing import Any

from logos_contract import Inputs
from logos_engine import Tool
from logos_engine.context import RunContext
from logos_engine.harness import Actor, HarnessTool, Workspace, current_workspace
from pydantic import BaseModel

from logos_experiment_design import items
from logos_experiment_design.plan import assemble, lock_for
from logos_experiment_design.tools.common import first, refuse
from logos_experiment_design.tools.prior import prior_pending
from logos_experiment_design.workspace import hypotheses_of, put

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


def claim_words(key: str) -> str:
    """The exposure and the outcome of a claim key in plain words, without its direction."""
    parts = [p for p in re.split(r"\||->", key) if any(c.isalpha() for c in p)]
    return " and ".join(p.replace("+", " and ").replace("_", " ") for p in parts[:2])


def _runs(count: int) -> str:
    return f"{count} earlier run" + ("" if count == 1 else "s")


def not_fresh_note(ws: Workspace) -> str:
    """Which planned claims earlier runs on this dataset file already unsealed, with the number of
    runs and not their ids, in words for the lock question. Empty on a first run. It labels the
    plan and refuses nothing."""
    prior = Inputs(prior_unseals=ws.get("prior_unseals") or [])
    lines = []
    for h in hypotheses_of(ws):
        if earlier := prior.earlier_runs(h["claim_key"]):
            lines.append(f"{h['id']} ({claim_words(h['claim_key'])}): {_runs(earlier.count)}.")
    if lines:
        lines.insert(
            0, "Not fresh: earlier runs already saw this result on this file. Hypotheses affected:"
        )
    if unreadable := prior.earlier_runs(""):
        lines.append(
            f"{_runs(unreadable.count)} on this dataset file unsealed results whose claims could "
            "not be read, so any claim here may not be fresh."
        )
    return "\n".join(lines)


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
            describe=lambda args: not_fresh_note(current_workspace()),
        )
    ]
