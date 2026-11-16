"""A hypothesis from the exploration rows: code never stores one. The pairs that clear the rate are
candidates the agent and the researcher read; a hypothesis the agent proposes on a candidate carries
origin data, basis data and a trace to the logged scan, and it says so to the researcher."""

import json
from dataclasses import replace
from typing import Any

import pytest
from logos_contract.handoff import ContributionType, HypothesisBasis, Origin
from logos_contract.handoff_dataset import Timeline
from logos_engine.harness import Actor, Workspace, bound_workspace
from logos_engine.harness.contract import CheckResult

from logos_hypothesis import engine, snapshot_view
from logos_hypothesis.engine import CONTRACT, build_harness
from logos_hypothesis.evidence.evidence_map import cell_for_columns, contribution_type
from logos_hypothesis.evidence.rivals import distinguish
from logos_hypothesis.exploration import candidates, direction, question_lines
from logos_hypothesis.handoff import _entry
from logos_hypothesis.hypotheses import (
    DATA,
    EXPLORATION_SCANS,
    SelectArgs,
    _cell,
    _chosen_line,
    check_hypotheses,
    describe_selection,
    record_hypothesis,
    trace_problems,
)
from logos_hypothesis.inquiry import confounders_from_rivals
from tests.unit.test_hypotheses import args
from tests.unit.test_student_claim import workspace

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


def proposed(ws: Workspace, origin: str = "model", pair: str = "elsewhere") -> None:
    """Adds a hypothesis of the given origin on the given pair to the stored ones."""
    ws.put(
        "hypotheses",
        [*(ws.get("hypotheses") or []), {"id": "H9", "origin": origin, "pair_key": pair}],
        Actor.agent,
    )


def without_confounders(ws: Workspace) -> None:
    ws.put("hypotheses", [{**h, "confounders": []} for h in ws.get("hypotheses")], Actor.code)


def settle_the_review(monkeypatch) -> None:
    settled = [
        replace(item, check=lambda _ws: CheckResult(ok=True))
        if item.outcome == engine.REVIEW
        else item
        for item in CONTRACT
    ]
    monkeypatch.setattr(engine, "CONTRACT", settled)


def test_code_stores_no_hypothesis_from_the_scan_and_the_agent_has_no_tool_to_ask_for_one(
    monkeypatch,
):
    exposure, _, outcome = columns()
    ws = scanned(_test(exposure, outcome, 1, 0.01))
    proposed(ws)  # the agent has proposed a hypothesis of its own, on another pair
    settle_the_review(monkeypatch)
    before = ws.get("hypotheses")
    call = engine._set_by_code(ws)
    assert call is None or call[0] != "record_data_hypotheses"
    assert ws.get("hypotheses") == before  # nothing was stored, so no origin data exists
    assert [h["origin"] for h in ws.get("hypotheses")] == ["model"]
    names = {ht.tool.name for ht in build_harness().tools}
    assert "record_data_hypotheses" not in names and "propose_hypothesis" in names  # the control


def test_a_selection_is_not_held_back_for_a_scan_code_no_longer_stores():
    guards = {getattr(g, "__name__", "") for g in build_harness().guards}
    assert "select_after_data" not in guards and "select_guard" in guards  # the control


def test_a_candidate_the_researcher_adds_with_its_rank_is_the_researcher_s():
    exposure, _, outcome = columns()
    for actor, origin in ((Actor.user, "user"), (Actor.agent, DATA)):  # the agent is the control
        test = _test(exposure, outcome, 1, 0.01)
        ws = scanned(test)
        made = record_hypothesis(ws, candidate_args(test), actor)
        assert "id" in made, made
        (h,) = ws.get("hypotheses")
        assert h["origin"] == origin


def test_a_candidate_is_no_hypothesis_when_the_agent_proposes_its_pair_without_the_rank():
    exposure, _, outcome = columns()
    test = _test(exposure, outcome, 1, 0.01)
    ws = scanned(test)
    own = candidate_args(test, scan_rank=None, basis="theory", mechanism="Size shapes the job.")
    made = record_hypothesis(ws, own)
    assert "id" in made, made
    (h,) = ws.get("hypotheses")
    assert h["origin"] != DATA and h["basis"] != HypothesisBasis.data.value
    assert "exploration" not in h and trace_problems(h, ws) == []


def test_the_scan_gives_the_agent_the_candidates_with_a_rank_and_no_estimate():
    exposure, _, outcome = columns()
    ws = scanned(_test(exposure, outcome, 2, 0.01), _test("Age", outcome, 3, 0.9))
    (view,) = build_harness().agent_views[EXPLORATION_SCANS](ws, ws.get(EXPLORATION_SCANS))
    assert view["candidates"] == [
        {"exposure": exposure, "outcome": outcome, "direction": "> 0", "rank": 2}
    ]
    assert "0.4321" not in json.dumps(view)


def test_a_rank_that_is_no_candidate_is_refused_and_the_ranks_there_are_are_named():
    exposure, age, outcome = columns()
    ws = scanned(_test(exposure, outcome, 1, 0.01), _test(age, outcome, 2, 0.9))
    for rank in (2, 7):  # a pair over the rate, and a rank the scan never gave
        refusal = record_hypothesis(ws, candidate_args(_test(exposure, outcome, rank, 0.01)))[
            "error"
        ]
        assert "no candidate of the exploration scan" in refusal and "[1]" in refusal
    assert ws.get("hypotheses") is None


def test_a_candidate_proposed_on_other_columns_than_its_pair_is_refused():
    exposure, age, outcome = columns()
    ws = scanned(_test(exposure, outcome, 1, 0.01))
    refusal = record_hypothesis(ws, candidate_args(_test(age, outcome, 1, 0.01)))["error"]
    assert exposure in refusal and outcome in refusal and "rank 1" in refusal
    assert ws.get("hypotheses") is None


def test_a_rank_without_any_exploration_scan_is_refused():
    ws = workspace()
    refusal = record_hypothesis(ws, candidate_args(_test("OrgSize", "JobSat", 1, 0.01)))["error"]
    assert "no exploration scan" in refusal


def test_a_pair_that_clears_the_rate_becomes_a_hypothesis_with_its_trace():
    exposure, _, outcome = columns()
    ws = scanned(_test(exposure, outcome, 1, 0.01, negative=True))
    assert record(ws) == {"ids": ["H1"]}
    (h,) = ws.get("hypotheses")
    assert (h["origin"], h["basis"]) == (DATA, HypothesisBasis.data.value)
    assert h["prediction"] == "< 0"
    assert h["variables"]["exposure"] == [exposure]
    # the sentence has the shape an agent writes: population, concept labels, direction
    peco = ws.get("protocol")["peco"]
    assert peco["population"] and "exploration" not in h["statement"]  # the agent's own words
    assert h["exploration"] == {
        "scan_id": "scan-1",
        "op": "exposure_scan",
        "args_digest": "d" * 64,
        "part": "exploration",
        "rows": 900,
        "pairs_tested": 12,
        "rank": 1,
    }
    assert trace_problems(h, ws) == []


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


def test_a_pair_over_the_rate_is_no_candidate_and_the_log_keeps_it():
    exposure, _, outcome = columns()
    ws = scanned(_test(exposure, outcome, 1, 0.5))
    proposed(ws)
    assert candidates(ws.get(EXPLORATION_SCANS)[0]) == []
    assert [h["origin"] for h in ws.get("hypotheses")] == ["model"]
    assert len(ws.get(EXPLORATION_SCANS)[0]["tests"]) == 1


def test_every_candidate_may_be_proposed_with_no_cap_and_a_pair_is_claimed_once():
    first, second, outcome = columns()
    ws = scanned(
        _test(first, outcome, 1, 0.01),
        _test(second, outcome, 2, 0.02),
        _test("RemoteWork", outcome, 3, 0.03),
    )
    assert record(ws) == {"ids": ["H1", "H2", "H3"]}
    again = record_hypothesis(ws, candidate_args(_test(first, outcome, 1, 0.01)))
    assert "already makes the claim" in again["error"]  # one claim for each pair
    assert len(ws.get("hypotheses")) == 3


def test_a_cell_with_prior_studies_labels_the_hypothesis_and_does_not_drop_it():
    on_map, off_map, outcome = columns()
    ws = scanned(_test(on_map, outcome, 1, 0.01), _test(off_map, outcome, 2, 0.02))
    record(ws)
    known, unknown = ws.get("hypotheses")
    cell = _cell(ws, "size", "satisfaction")
    assert cell is not None and cell.card_ids == ["c1"]  # prior studies stand on this pair
    assert (known["exposure"], known["outcome"]) == ("size", "satisfaction")
    expected = contribution_type(cell_for_columns(cell, known["variables"])).value
    assert known["contribution_type"] == expected
    assert unknown["contribution_type"] == ContributionType.search_limited.value
    assert "H1:" not in check_hypotheses(ws).reason  # the label refuses nothing
    assert known["confounders"] and unknown["confounders"]  # the agent named them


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


def test_a_pair_over_the_rate_cannot_stand_behind_a_trace():
    exposure, _, outcome = columns()
    ws = scanned(_test(exposure, outcome, 1, 0.01))
    record(ws)
    (h,) = ws.get("hypotheses")
    scan = ws.get(EXPLORATION_SCANS)[0]
    scan["tests"][0]["q_value"] = 0.5
    ws.put(EXPLORATION_SCANS, [scan], Actor.code)
    assert "does not match" in trace_problems(h, ws)[0]


def test_a_hypothesis_with_no_data_basis_needs_no_trace():
    ws = workspace()
    other = {"id": "H1", "origin": "literature", "basis": "gap", "variables": {}}
    assert trace_problems(other, ws) == []


def test_the_question_says_it_comes_from_exploration_data_and_counts_the_tests():
    exposure, _, outcome = columns()
    ws = scanned(_test(exposure, outcome, 1, 0.01))
    record(ws)
    (h,) = ws.get("hypotheses")
    with bound_workspace(ws):
        line = _chosen_line(h, False, 200)
    assert "From exploration data" in line
    assert "scan of all 900 rows set aside for exploration" in line
    assert "tested 12 column pairs" in line and "rank 1" in line
    assert "Basis: the exploration rows of the table." in line
    assert "0.4321" not in line


def test_the_hand_off_carries_the_trace_and_the_data_origin():
    exposure, _, outcome = columns()
    ws = scanned(_test(exposure, outcome, 1, 0.01))
    record(ws)
    (h,) = ws.get("hypotheses")
    entry = _entry(ws, h, "H1", [], [])
    assert entry.origin == Origin.data and entry.basis == HypothesisBasis.data
    assert entry.exploration.rank == 1 and entry.exploration.part == "exploration"
    assert entry.exploration.args_digest == "d" * 64


def test_the_student_claim_is_stored_first_and_a_selection_is_not_made_for_it_alone():
    exposure, _, outcome = columns()
    ws = scanned(_test(exposure, outcome, 1, 0.01))
    ws.put(
        "student_claim",
        {
            "status": "stated",
            "topic": "t",
            "question": "q",
            "why": "w",
            "exposure": exposure,
            "outcome": outcome,
            "direction": "> 0",
        },
        Actor.user,
    )
    items = {item.key: item for item in CONTRACT}
    assert items["hypotheses"].by_code(ws)[0] == "record_student_claim"
    assert items["selected_set"].by_code(ws) is None


def _rival(kind: str, columns: list[str]) -> dict[str, Any]:
    return {
        "kind": kind,
        "statement": "A rival explanation.",
        "columns": columns,
        "card_ids": [],
        "distinguishable": bool(columns),
    }


def _with_covariate(ws: Workspace, column: str) -> None:
    snapshot = ws.get("snapshot")
    rows = [
        {**row, "role": "covariate"} if row["column"] == column else row
        for row in snapshot["dictionary"]
    ]
    ws.put("snapshot", {**snapshot, "dictionary": rows}, Actor.code)


def _line_with_rivals(ws: Workspace, h: dict[str, Any], given: list[dict[str, Any]]) -> str:
    ws.put("rivals", {h["id"]: {"rivals": given, "surprise": []}}, Actor.code)
    with bound_workspace(ws):
        return _chosen_line(h, False, 200)


def test_the_question_does_not_call_a_confounder_missing_beside_a_rival_that_names_one():
    exposure, age, outcome = columns()
    ws = scanned(_test(exposure, outcome, 1, 0.01))
    record(ws)
    without_confounders(ws)
    _with_covariate(ws, age)
    (h,) = ws.get("hypotheses")
    assert not h["confounders"]
    missing = "name at least one confounder"
    # the line no column measures names no confounder: the check still asks for one
    base = [_rival("reverse_order", [exposure, outcome]), _rival("confounder", [])]
    assert missing in _line_with_rivals(ws, h, base)
    # a confounder rival on a covariate column outside the claim is a named confounder
    line = _line_with_rivals(ws, h, [*base, _rival("confounder", [age])])
    assert missing not in line
    assert "Rivals:" in line and f"confounder ({age};" in line


def test_a_confounder_rival_on_a_column_of_the_claim_is_no_named_confounder():
    exposure, age, outcome = columns()
    ws = scanned(_test(exposure, outcome, 1, 0.01))
    record(ws)
    # even marked as a covariate, a column of the claim is no third variable
    for covariate in (age, exposure, outcome):
        _with_covariate(ws, covariate)
    without_confounders(ws)
    (h,) = ws.get("hypotheses")
    base = [_rival("reverse_order", [exposure, outcome]), _rival("confounder", [])]
    for column in (exposure, outcome):
        assert "name at least one confounder" in _line_with_rivals(
            ws, h, [*base, _rival("confounder", [column])]
        )


NONE_ORDER = Timeline(tiers=["unordered"])


def _with_role(ws: Workspace, column: str, role: str) -> None:
    snapshot = ws.get("snapshot")
    rows = [
        {**row, "role": role} if row["column"] == column else row for row in snapshot["dictionary"]
    ]
    ws.put("snapshot", {**snapshot, "dictionary": rows}, Actor.code)


@pytest.mark.parametrize(
    ("role", "named"),
    [
        ("other", True),
        ("covariate", True),
        ("exposure", False),
        ("key", False),
        ("filter", False),
        ("outcome", False),
    ],
)
def test_the_rival_and_the_confounder_check_read_one_rule_of_the_column_role(role, named):
    # a dataset stage marks most columns "other": a confounder rival on such a column is told
    # apart by adjusting for it, so the same column stands as a named confounder; another
    # exposure, a key, a filter or an outcome is neither
    exposure, age, outcome = columns()
    ws = scanned(_test(exposure, outcome, 1, 0.01))
    record(ws)
    without_confounders(ws)
    _with_role(ws, age, role)
    (h,) = ws.get("hypotheses")
    rival = _rival("confounder", [age])
    told, _ = distinguish(rival, h, NONE_ORDER, snapshot_view.dictionary(ws.get("snapshot")))
    base = [_rival("reverse_order", [exposure, outcome]), _rival("confounder", [])]
    line = _line_with_rivals(ws, h, [*base, rival])
    assert told is named
    assert ("name at least one confounder" not in line) is named


def test_a_data_hypothesis_names_the_measured_columns_of_its_confounder_rivals():
    exposure, _, outcome = columns()
    ws = scanned(_test(exposure, outcome, 1, 0.01))
    record(ws)
    without_confounders(ws)
    (h,) = ws.get("hypotheses")
    assert h["confounders"] == []
    rival = {"kind": "confounder", "columns": ["Age", outcome, "NoSuchColumn"]}
    records = {"H1": {"rivals": [rival, {"kind": "reverse_order", "columns": ["RemoteWork"]}]}}
    confounders_from_rivals(ws, records, ["H1"])
    (h,) = ws.get("hypotheses")
    assert [c["column"] for c in h["confounders"]] == ["Age"]  # in the claim or unknown: left out
    # positive control: a hypothesis an agent wrote keeps its own confounders, none added
    ws.put("hypotheses", [{**h, "origin": "literature", "confounders": []}], Actor.code)
    confounders_from_rivals(ws, records, ["H1"])
    assert ws.get("hypotheses")[0]["confounders"] == []


def test_a_pair_of_labels_becomes_a_hypothesis_that_its_outcome_differs_across_levels():
    _, _, outcome = columns()
    labels = {**_test("RemoteWork", outcome, 1, 0.01), "estimate": None, "se": None, "levels": 3}
    ws = scanned(labels)
    assert record(ws) == {"ids": ["H1"]}
    (h,) = ws.get("hypotheses")
    assert h["prediction"] == "!= 0"
    assert h["origin"] == DATA and h["variables"]["exposure"] == ["RemoteWork"]


def test_the_question_lists_the_candidates_no_selected_hypothesis_tests_with_their_data_label():
    claimed, free, outcome = columns()
    first = _test(claimed, outcome, 1, 0.01, negative=True)
    ws = scanned(first, _test(free, outcome, 2, 0.02))
    made = record_hypothesis(ws, candidate_args(first))
    with bound_workspace(ws):
        text = describe_selection(SelectArgs(ids=[made["id"]], primary=made["id"]))
        none = " ".join(question_lines(ws, []))
    assert f"data candidate, rank 2: {free} -> {outcome}; higher exposure, higher outcome" in text
    assert "data candidate, rank 1" not in text  # a selected hypothesis tests it
    # the control: with nothing selected both candidates are listed
    assert "data candidate, rank 1" in none and "data candidate, rank 2" in none
    assert "0.4321" not in text and "0.0123" not in text  # no estimate of the rows reaches it
