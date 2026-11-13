"""A hypothesis from the exploration rows: code writes it with origin data, basis data and a trace
to the logged scan, and it says so to the researcher."""

import json
from dataclasses import replace
from typing import Any

import pytest
from logos_contract.actions import ActionGroup, ActionType
from logos_contract.handoff import ContributionType, HypothesisBasis, Origin
from logos_contract.handoff_dataset import Timeline
from logos_engine.harness import Actor, Workspace, bound_workspace
from logos_engine.harness.contract import CheckResult

from logos_hypothesis import engine, snapshot_view
from logos_hypothesis.engine import CONTRACT
from logos_hypothesis.evidence.evidence_map import cell_for_columns, contribution_type
from logos_hypothesis.evidence.rivals import distinguish
from logos_hypothesis.exploration import (
    RECORD_TOOL,
    RECORDED,
    data_call,
    data_tools,
    select_after_data,
    statement,
)
from logos_hypothesis.handoff import _entry
from logos_hypothesis.hypotheses import (
    DATA,
    EXPLORATION_SCANS,
    PROPOSE,
    SELECT_SET,
    _cell,
    _chosen_line,
    check_hypotheses,
    trace_problems,
)
from logos_hypothesis.inquiry import confounders_from_rivals
from logos_hypothesis.settings import HypothesisSettings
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


class _Ctx:
    settings = HypothesisSettings()


def columns() -> tuple[str, str, str]:
    """A column on a map cell with a card, a column off the map, and the outcome."""
    return "OrgSize", "Age", "JobSat"


def scanned(*tests: dict) -> Workspace:
    ws = workspace()
    ws.put(EXPLORATION_SCANS, [{**SCAN, "tests": list(tests)}], Actor.code)
    return ws


def record(ws: Workspace) -> dict[str, Any]:
    tool = next(ht.tool for ht in data_tools() if ht.tool.name == RECORD_TOOL)
    with bound_workspace(ws):
        return tool.run(_Ctx(), tool.args())  # type: ignore[arg-type]


def proposed(ws: Workspace, origin: str = "model", pair: str = "elsewhere") -> None:
    """Adds a hypothesis of the given origin on the given pair to the stored ones."""
    ws.put(
        "hypotheses",
        [*(ws.get("hypotheses") or []), {"id": "H9", "origin": origin, "pair_key": pair}],
        Actor.agent,
    )


def test_the_scan_waits_for_the_agent_and_then_fills_only_the_pairs_still_free():
    claimed, free, outcome = columns()
    ws = scanned(_test(claimed, outcome, 1, 0.01), _test(free, outcome, 2, 0.02))
    assert data_call(ws) is None  # nothing proposed yet
    coded = scanned(_test(claimed, outcome, 1, 0.01))
    proposed(coded, origin="student")
    assert data_call(coded) is None  # a hypothesis code wrote is not the agent's proposal
    alone = scanned(_test(claimed, outcome, 1, 0.01))
    record(alone)
    (on_claimed,) = alone.get("hypotheses")
    proposed(ws, pair=on_claimed["pair_key"])
    assert data_call(ws)[0] == RECORD_TOOL
    assert len(record(ws)["ids"]) == 1
    written = [h for h in ws.get("hypotheses") if h["origin"] == DATA]
    assert [h["variables"]["exposure"] for h in written] == [[free]]
    assert ws.get(RECORDED)["already_claimed"] == [on_claimed["pair_key"]]


def test_a_selection_waits_until_code_has_stored_the_hypotheses_of_the_scan():
    exposure, _, outcome = columns()
    ws = scanned(_test(exposure, outcome, 1, 0.01))
    proposed(ws)
    select = ActionType(name=SELECT_SET, group=ActionGroup.object_drafting)
    with bound_workspace(ws):
        assert "not yet stored" in select_after_data(select, {"ids": ["H9"]})
        assert select_after_data(PROPOSE, {}) is None
    record(ws)
    with bound_workspace(ws):
        assert select_after_data(select, {"ids": ["H9"]}) is None


def test_code_chooses_nothing_for_the_set_while_the_literature_review_can_still_change(
    monkeypatch,
):
    exposure, _, outcome = columns()
    ws = scanned(_test(exposure, outcome, 1, 0.01))
    proposed(ws)
    assert data_call(ws)[0] == RECORD_TOOL
    review = [item for item in CONTRACT if item.outcome == engine.REVIEW]
    assert any(not item.check(ws).ok for item in review)  # this workspace has no search log
    assert engine._set_by_code(ws) is None
    settled = [
        replace(item, check=lambda _ws: CheckResult(ok=True)) if item in review else item
        for item in CONTRACT
    ]
    monkeypatch.setattr(engine, "CONTRACT", settled)
    assert engine._set_by_code(ws)[0] == RECORD_TOOL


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
    assert h["statement"].startswith(f"Among {peco['population'].strip()}, greater ")
    assert f"({exposure})" in h["statement"] and "lower" in h["statement"]
    assert f"({outcome})." in h["statement"] and "exploration" not in h["statement"]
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


def test_a_pair_over_the_rate_gives_no_call_and_the_log_keeps_it():
    exposure, _, outcome = columns()
    ws = scanned(_test(exposure, outcome, 1, 0.5))
    proposed(ws)
    assert data_call(ws) is None
    assert [h["origin"] for h in ws.get("hypotheses")] == ["model"]
    assert len(ws.get(EXPLORATION_SCANS)[0]["tests"]) == 1


def test_the_best_ranks_are_kept_up_to_the_cap_and_the_call_runs_once():
    first, second, outcome = columns()
    ws = scanned(
        _test(first, outcome, 1, 0.01),
        _test(second, outcome, 2, 0.02),
        _test("third", outcome, 3, 0.03),
    )
    assert HypothesisSettings().exploration_max_hypotheses == 2
    assert record(ws) == {"ids": ["H1", "H2"]}
    proposed(ws)
    assert data_call(ws) is None
    assert ws.get(RECORDED)["ids"] == ["H1", "H2"]


def test_a_pair_a_hypothesis_already_claims_is_not_written_twice():
    exposure, _, outcome = columns()
    ws = scanned(_test(exposure, outcome, 1, 0.01))
    record(ws)
    ws.put(RECORDED, None, Actor.code)
    assert record(ws) == {"ids": []}
    assert len(ws.get("hypotheses")) == 1
    assert ws.get(RECORDED)["already_claimed"] == [ws.get("hypotheses")[0]["pair_key"]]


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
    assert known["known_gaps"] and "confounder" in known["known_gaps"][0]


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


def test_the_student_claim_is_stored_before_the_scan_hypotheses():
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
    assert items["selected_set"].by_code(ws) is None  # the scan waits for the agent's proposal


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
    _with_role(ws, age, role)
    (h,) = ws.get("hypotheses")
    rival = _rival("confounder", [age])
    told, _ = distinguish(rival, h, NONE_ORDER, snapshot_view.dictionary(ws.get("snapshot")))
    base = [_rival("reverse_order", [exposure, outcome]), _rival("confounder", [])]
    line = _line_with_rivals(ws, h, [*base, rival])
    assert told is named
    assert ("name at least one confounder" not in line) is named


def test_the_sentence_names_the_columns_and_says_differs_for_a_pair_with_no_direction():
    assert statement(None, ("remote", "RemoteWork"), ("sat", "JobSat"), "!= 0") == (
        "JobSat differs across the levels of RemoteWork."
    )
    assert statement(None, ("x", "Age"), ("sat", "JobSat"), "> 0") == (
        "Greater Age goes with higher JobSat."
    )


def test_a_data_hypothesis_names_the_measured_columns_of_its_confounder_rivals():
    exposure, _, outcome = columns()
    ws = scanned(_test(exposure, outcome, 1, 0.01))
    record(ws)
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
    assert "differs across the levels of" in h["statement"] and "(RemoteWork)" in h["statement"]
