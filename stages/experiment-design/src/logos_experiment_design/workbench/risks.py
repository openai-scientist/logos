"""The risks the independent reviewer raised that are still open when the plan is locked.

In a workbench run a blocking finding of the reviewer does not hold the lock: it joins the lock
question and the plan as a named gap, and the researcher decides."""

from __future__ import annotations

from typing import Any

from logos_engine.harness import Workspace
from logos_engine.harness.review import reviewed_record

from logos_experiment_design.workbench import state

#: The workspace object the review of the plan is stored under.
PLAN_OBJECT = "plan"
LABEL = "Rủi ro reviewer nêu"


def open_findings(ws: Workspace) -> list[dict[str, Any]]:
    """The blocking findings of the review of the current version of the plan that stay open:
    each with its anchor (the field) and the scenario that fails."""
    record = reviewed_record(ws, PLAN_OBJECT)
    return list((record or {}).get("known_risks") or [])


def risk_lines(ws: Workspace) -> list[str]:
    return [f"{LABEL}: {r['anchor']}: {r['failure_scenario']}" for r in open_findings(ws)]


def record_gaps(ws: Workspace) -> None:
    """Make each open finding a gap of the plan, named ``review_finding_open``, with its field and
    its words; findings that are no longer open leave no gap."""
    state.drop_gaps(ws, state.REVIEW_FINDING_OPEN)
    for risk in open_findings(ws):
        state.add_gap(ws, state.REVIEW_FINDING_OPEN, risk["anchor"], risk["failure_scenario"])
