"""The independent review of the analysis plan: the Methodologist reads the plan as the hand-off
publishes it and code confirms each finding by its quote.

The review runs before the researcher is asked to lock the plan, so the question shows the
findings. A repair at that point would leave the design diagnosis stale and no contract item would
check it again, so a confirmed blocking finding is kept as a known risk, shown in the question and
published as a gap. The reviewer is shown the decision records by id, and each confirmed finding
names the one it bears on: it is attached to that record as an open challenge, and the agent
answers it before the lock question (``logos_engine.challenges``). The lock guard saves the plan
it is about to commit as the workspace object ``plan``; a version already reviewed there is not
reviewed again by the final step. When the researcher never reaches the lock question, the final
step reviews the plan as published."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from logos_contract.actions import ActionType
from logos_contract.handoff_dataset import Timeline
from logos_engine.harness import Actor, Workspace, current_workspace, object_guard

from logos_experiment_design.chosen import method_of
from logos_experiment_design.ledger import records, sync_all
from logos_experiment_design.plan import assemble
from logos_experiment_design.tools.lock import LOCK_PLAN
from logos_experiment_design.workspace import (
    EXPLORE,
    chosen_of,
    hypotheses_of,
    mapping,
    put,
    row_mode_of,
    timeline_of,
)

OBJECT = "plan"
#: The most characters of the plan the reviewer is shown; the parts it judges come first.
MAX_CHARS = 60_000
DUTY = (
    "For a chosen node's own code, cite its node-specific analysis record and check which "
    "quantity the code returns. "
    "Check that each estimand matches its hypothesis statement (population, exposure contrast, "
    "outcome, summary measure); that the adjustment set of the causal diagram fits the "
    "confounders the plan states and adjusts for no collider or mediator; that the time zero of "
    "each causal claim is the point where eligibility is met and assignment is made, before the "
    "outcome is counted, given the recorded time order of the exposure (see "
    "time_zero); that the decision rule matches the SESOI (its metric, its direction, its "
    "source); that the family structure "
    "handles multiplicity across the whole family of hypotheses; and that the power "
    "assumptions behind each label (exploratory or confirmatory) are stated; an exploratory "
    "label alone does not make a plan post hoc, since the label also weighs power and the limits "
    "of the diagnosis: read the round's row_mode for how the plan will be run. The plan names its "
    "round: the tests it describes run on the rows of that round's row_mode. A first_answer or a "
    "tried design on a hypothesis is exploration evidence from an earlier round; it is not the "
    "test the plan will run, so do not call the plan wrong because that evidence was computed on "
    "exploration rows. A row of the interpretation table is a possible verdict under its "
    "condition, not a result: read the condition of a row before you call its verdict a defect, "
    "and do not ask that a confirmatory rule be fitted to the exploration estimate. A smallest "
    "effect of interest that the plan does not set limits what the plan can say about the size "
    "of an effect: report it as major, not blocking, unless the plan claims a meaningful size. "
    "Read earlier_facts: for each estimate that surprises (a sign or a size that changes between "
    "the designs tried on the exploration rows, or that a lead or a rival's prediction did not "
    "foresee), ask whether the plan explains it (an adjustment set, a fork, a rival test, a "
    "limit) and name the one that does not; such a finding stays open for the researcher and "
    "never blocks the lock."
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
    # the time zero comes right after the hypotheses, so a long plan cuts the later parts first
    return {
        "round": _round(ws),
        "hypotheses": shown.pop("hypotheses"),
        "earlier_facts": _earlier_facts(ws),
        "time_zero": _time_zero(ws),
        **shown,
    }


def _earlier_facts(ws: Workspace) -> dict[str, Any]:
    """For each hypothesis, what the earlier stages and the exploration rows already showed, as
    code states it: the dataset stage's leads on either end, the falsification and the rivals'
    predictions of the hypothesis stage, and the estimate under each design tried on the
    exploration rows with whether its sign differs from the main one. The reviewer asks whether
    each number that surprises is explained by the plan. Nothing here is a verdict."""
    leads = mapping(ws, "snapshot").get("leads") or []
    answers = mapping(ws, "first_answers")
    tried = mapping(ws, "tried_designs")
    found: dict[str, Any] = {}
    for h in hypotheses_of(ws):
        ends = {*(h.get("exposure") or []), *(h.get("outcome") or [])}
        main = answers.get(h["id"]) or {}
        estimates = [
            {"covariates": t.get("covariates"), "estimate": t.get("estimate"), "by": t.get("by")}
            for t in tried.get(h["id"]) or []
            if t.get("estimate") is not None
        ]
        base = main.get("estimate")
        found[h["id"]] = {
            "leads": [
                {
                    k: lead.get(k)
                    for k in ("column", "target", "kind", "label", "n", "p_value")
                    if k in lead
                }
                for lead in leads
                if lead.get("column") in ends or lead.get("target") in ends
            ],
            "falsification": h.get("falsification"),
            "rival_predictions": [
                {"statement": r.get("statement"), "prediction": r.get("prediction")}
                for r in (h.get("inquiry") or {}).get("rivals") or []
                if r.get("prediction")
            ],
            "main_estimate": base,
            "tried_estimates": [
                {
                    **e,
                    "sign_differs_from_main": base is not None and e["estimate"] * base < 0,
                }
                for e in estimates
            ],
        }
    return found


def _round(ws: Workspace) -> dict[str, Any]:
    """The round the plan belongs to and the rows its tests will read, so the reviewer does not
    take the exploration evidence kept on a hypothesis for the test the plan will run."""
    row_mode = row_mode_of(ws)
    exploring = row_mode == EXPLORE
    return {
        "row_mode": row_mode,
        "tests_read": "exploration rows" if exploring else "sealed confirmation rows",
        "earlier_round_evidence": (
            []
            if exploring
            else ["hypotheses.*.first_answer", "hypotheses.*.tried_designs", "hypotheses.*.outlook"]
        ),
        "chosen_findings": [
            {**found, "method": method_of(found)} if found.get("method") else found
            for found in chosen_of(ws)
        ],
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
        if ws.get("lock") is None:
            sync_all(ws)
        plan = reviewed(ws)
        if ws.get(OBJECT) != plan:
            put(ws, OBJECT, plan, Actor.code)
    return None


def readable(ws: Workspace) -> dict[str, Any]:
    """The stored records the reviewer may read to check the plan: the dataset's findings (no data
    row) and dictionary by column, and the decision rules by hypothesis id (each says where its
    SESOI came from). The answers of the data host's releases are hidden from every agent and are
    not listed."""
    snapshot = mapping(ws, "snapshot")
    return {
        "findings": snapshot.get("findings") or [],
        "dictionary": {row["column"]: row for row in snapshot.get("dictionary") or []},
        "decision_rules": mapping(ws, "decision_rules"),
    }


METHODOLOGIST = object_guard(
    "the Methodologist",
    {"estimand", "design", "multiplicity", "power", "decision_rule"},
    DUTY,
    reviewed,
    object_name=OBJECT,
    max_chars=MAX_CHARS,
    records=readable,
    addresses=records,
    # The provider's front cuts a call that answers nothing for about two minutes; an unbounded
    # effort on a long plan ran past it on every turn and the review never finished. A bounded
    # effort keeps each turn inside that limit, and a transient failure gets one retry.
    call_options={"reasoning_effort": "medium", "max_attempts": 2, "deadline_sec": 300},
    outage_as_gap=True,
)
