"""The independent review of the analysis plan: the Methodologist reads the plan as the hand-off
publishes it and code confirms each finding by its quote.

The review runs before the researcher is asked to lock the plan, so the question shows the
findings. A repair at that point would leave the design diagnosis stale and no contract item would
check it again, so a confirmed blocking finding is kept as a known risk, shown in the question and
published as a gap. A confirmed finding about a decision record (the plan shows the premise
records by id) is attached to it as an open challenge, and the agent answers it
(``tools.challenges``). The lock guard saves the plan it is about to commit as the workspace object
``plan``; a version already reviewed there is not reviewed again by the final step. When the
researcher never reaches the lock question, the final step reviews the plan as published."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from logos_contract.actions import ActionType
from logos_contract.handoff_dataset import Timeline
from logos_engine.decisions import REVIEW_NOTE, review_view
from logos_engine.harness import Actor, Workspace, current_workspace, object_guard

from logos_experiment_design.ledger import records
from logos_experiment_design.plan import assemble
from logos_experiment_design.tools.lock import LOCK_PLAN
from logos_experiment_design.workspace import hypotheses_of, mapping, timeline_of

OBJECT = "plan"
#: The most characters of the plan the reviewer is shown; the parts it judges come first.
MAX_CHARS = 60_000
DUTY = (
    "Check that each estimand matches its hypothesis statement (population, exposure contrast, "
    "outcome, summary measure); that the adjustment set of the causal diagram fits the "
    "confounders the plan states and adjusts for no collider or mediator; that the time zero of "
    "each causal claim is the point where eligibility is met and assignment is made, before the "
    "outcome is counted, given the recorded time order of the exposure (see "
    "time_zero); that the decision rule matches the SESOI (its metric, its direction, its "
    "source); that the family structure "
    "handles multiplicity across the whole family of hypotheses; and that the power "
    "assumptions behind each label (exploratory or confirmatory) are stated. " + REVIEW_NOTE
)
_ORDER = (
    "hypotheses",
    "family_structure",
    "robustness",
    "external_validation",
    "design_diagnosis",
    "figure_slots",
)


def reviewed(ws: Workspace) -> dict[str, Any]:
    """The plan the hand-off publishes, without its ids and hashes."""
    built = assemble(ws).model_dump(mode="json")
    shown = {key: built[key] for key in _ORDER}
    # the time zero and the records come right after the hypotheses, so a long plan cuts the
    # later parts first
    return {
        "hypotheses": shown.pop("hypotheses"),
        "time_zero": _time_zero(ws),
        "records": review_view(records(ws)),
        **shown,
    }


def _time_zero(ws: Workspace) -> dict[str, Any]:
    """For each causal claim, the time zero its protocol states and the time order of its exposure,
    so the reviewer judges the text against what the table can show: the status of its place on
    the timeline."""
    protocols, estimands = mapping(ws, "protocols"), mapping(ws, "estimands")
    timeline = timeline_of(ws)
    found: dict[str, Any] = {}
    for h in hypotheses_of(ws):
        if h["claim_type"] != "causal":
            continue
        exposure = (estimands.get(h["id"], {}).get("exposure") or {}).get("variable")
        exposure = exposure or h["exposure"][0]
        found[h["id"]] = {
            "stated": (protocols.get(h["id"]) or {}).get("time_zero", ""),
            "exposure": exposure,
            "exposure_time_status": exposure_time_status(timeline, exposure, h["outcome"]),
        }
    return found


def exposure_time_status(timeline: Timeline, exposure: str, outcomes: Sequence[str]) -> str:
    """How far the timeline shows ``exposure`` before ``outcomes``: ``confirmed`` when it confirms
    that order, ``not_before_outcome`` when every place is confirmed and the order does not hold,
    and otherwise the status of the first place not confirmed, the exposure's before an outcome's.
    With no outcome to compare, the status of the exposure's own place."""
    if outcomes and all(timeline.precedes(exposure, o) for o in outcomes):
        return "confirmed"
    claims = [timeline.columns.get(column) for column in (exposure, *outcomes)]
    statuses = [claim.status if claim else "unknown" for claim in claims]
    unsettled = next((status for status in statuses if status != "confirmed"), None)
    return unsettled or ("not_before_outcome" if outcomes else "confirmed")


def snapshot_guard(action: ActionType, args: dict[str, Any]) -> str | None:
    """Save the plan the lock would commit as the object ``plan``, once per distinct version, so
    the reviewers can judge it before the lock question. It never refuses."""
    if action.name == LOCK_PLAN:
        ws = current_workspace()
        plan = reviewed(ws)
        if ws.get(OBJECT) != plan:
            ws.put(OBJECT, plan, Actor.code)
    return None


def readable(ws: Workspace) -> dict[str, Any]:
    """The stored records the reviewer may read to check the plan: the dataset's findings (no data
    row) and dictionary by column, and the decision rules and SESOI statements by hypothesis id.
    The answers of the data host's releases are hidden from every agent and are not listed."""
    snapshot = mapping(ws, "snapshot")
    return {
        "findings": snapshot.get("findings") or [],
        "dictionary": {row["column"]: row for row in snapshot.get("dictionary") or []},
        "decision_rules": mapping(ws, "decision_rules"),
        "sesoi_statements": mapping(ws, "sesoi_statements"),
    }


METHODOLOGIST = object_guard(
    "the Methodologist",
    {"estimand", "design", "multiplicity", "power", "decision_rule"},
    DUTY,
    reviewed,
    object_name=OBJECT,
    max_chars=MAX_CHARS,
    records=readable,
)
