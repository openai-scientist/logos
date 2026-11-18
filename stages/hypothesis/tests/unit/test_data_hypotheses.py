"""A hypothesis from the exploration rows: code never stores one. The pairs that clear the rate are
candidates the agent and the researcher read; a hypothesis the agent proposes on a candidate carries
origin data, basis data and a trace to the logged scan, and it says so to the researcher."""

import json
from typing import Any

import pytest
from logos_contract.handoff_decisions import EXPLORATION_SEEN, in_force
from logos_engine.harness import Actor, Workspace

from logos_hypothesis import ledger
from logos_hypothesis.engine import build_harness
from logos_hypothesis.exploration import candidates, direction
from logos_hypothesis.hypotheses import (
    EXPLORATION_SCANS,
    check_hypotheses,
    record_hypothesis,
    trace_problems,
)
from tests.unit.test_hypotheses import args
from tests.unit.test_student_claim import agent_claim, workspace

SCAN = {
    "scan_id": "scan-1",
    "op": "exposure_scan",
    "args_digest": "d" * 64,
    "part": "exploration",
    "status": "answered",
    "level": 0.05,
    "rows": 900,
    "pairs_tested": 12,
    "skipped": 1,
}


def _test(exposure: str, outcome: str, rank: int, q: float, negative: bool = False) -> dict:
    return {
        "exposure": exposure,
        "outcome": outcome,
        "estimate": {"abs": 0.4321, "negative": negative},
        "se": 0.0123,
        "p_value": 0.0001,
        "n": 880,
        "effect": 0.2468,
        "q_value": q,
        "rank": rank,
    }


def columns() -> tuple[str, str, str]:
    """A column on a map cell with a card, a column off the map, and the outcome."""
    return "OrgSize", "Age", "JobSat"


def scanned(*tests: dict) -> Workspace:
    ws = workspace()
    ws.put(EXPLORATION_SCANS, [{**SCAN, "tests": list(tests)}], Actor.code)
    return ws


#: The concept key of each column the tests propose on; a column that is on no concept is its own.
KEYS = {"OrgSize": "size", "JobSat": "satisfaction"}


def candidate_args(test: dict[str, Any], **over: Any) -> Any:
    """The proposal of an agent on one candidate of the scan: its columns, its direction and its
    rank. The exposure and outcome name the concepts of the protocol when a column sits on one."""
    exposure, outcome = test["exposure"], test["outcome"]
    return args(
        statement=f"{exposure} goes with {outcome}.",
        exposure=KEYS.get(exposure, exposure),
        outcome=KEYS.get(outcome, outcome),
        card_ids=[],
        variables={"exposure": [exposure], "outcome": [outcome], "covariates": []},
        prediction=direction(test),
        confounders=[{"name": "a cause of both", "card_ids": ["c1"]}],
        constructs=[],
        **{"scan_rank": test["rank"], **over},
    )


def record(ws: Workspace) -> dict[str, Any]:
    """The agent proposes every candidate of the answered scan, in rank order."""
    (scan,) = ws.get(EXPLORATION_SCANS)
    ids = []
    for test in candidates(scan):
        made = record_hypothesis(ws, candidate_args(test))
        assert "id" in made, made
        ids.append(made["id"])
    return {"ids": ids}


def test_no_estimate_of_the_exploration_rows_enters_a_hypothesis():
    exposure, _, outcome = columns()
    ws = scanned(_test(exposure, outcome, 1, 0.01))
    record(ws)
    (h,) = ws.get("hypotheses")
    assert h["prior_effect_range"] is None
    assert "0.4321" in json.dumps(ws.get(EXPLORATION_SCANS))  # the log holds the estimate
    written = json.dumps(h)
    for number in ("0.4321", "0.0123", "0.2468", "0.0001"):
        assert number not in written


@pytest.mark.parametrize("served", [False, True])
def test_a_hypothesis_formed_after_its_pair_was_served_from_the_exploration_rows_is_recorded_so(
    served,
):
    # a literature hypothesis on OrgSize -> JobSat; the scan holds a candidate on that pair
    ws = scanned(_test("OrgSize", "JobSat", 1, 0.01))
    if served:  # the stage's own agent view serves the scans, as every look and read does
        view = build_harness().agent_views[EXPLORATION_SCANS]
        assert view(ws, ws.get(EXPLORATION_SCANS))[0]["candidates"]
    made = agent_claim(ws)
    assert "id" in made, made
    seen = in_force(ledger.held(ws), EXPLORATION_SEEN, made["id"])
    assert seen is not None and seen.by == "code"
    assert seen.value == (["exploration_scans"] if served else [])


@pytest.mark.parametrize(
    "change",
    [
        lambda h: h["exploration"].update(scan_id="scan-9"),
        lambda h: h["exploration"].update(args_digest="e" * 64),
        lambda h: h["exploration"].update(rank=9),
        lambda h: h["exploration"].update(pairs_tested=1),
        lambda h: h.update(variables={**h["variables"], "exposure": ["other"]}),
        lambda h: h.update(basis="theory"),
        lambda h: h.update(origin="model"),
        lambda h: h.pop("exploration"),
    ],
)
def test_a_trace_that_does_not_match_the_log_is_refused(change):
    on_map, off_map, outcome = columns()
    ws = scanned(_test(on_map, outcome, 1, 0.01), _test(off_map, outcome, 2, 0.02))
    record(ws)
    h, other = ws.get("hypotheses")
    assert trace_problems(h, ws) == []  # the unchanged trace holds
    assert "H1:" not in check_hypotheses(ws).reason
    change(h)
    assert len(trace_problems(h, ws)) == 1
    ws.put("hypotheses", [h, other], Actor.code)
    found = check_hypotheses(ws)
    assert not found.ok and "H1:" in found.reason
