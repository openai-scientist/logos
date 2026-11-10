"""A gap of the questionnaire in plain words: the tool offers only the open gaps, prints its rules,
refuses a sentence that does not match the gap with the rule and the fix, and the reading survives
a new screening."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
from logos_contract.handoff_dataset import Finding

from logos_dataset import gaps
from logos_dataset.tools import dataset_tools
from logos_dataset.tools.gaps import _schema
from logos_dataset.workspace import findings_of, put
from tests.support import call, meanings, prepared

GATE: dict[str, Any] = {
    "id": "screen:gated_missing:JobSat:Employment",
    "check_id": "gated_missing",
    "category": "completeness",
    "columns": ["JobSat", "Employment"],
    "levels": ["Student", "Retired"],
    "counts": {"n_missing": 40, "n_closed": 38, "n_rows": 200},
    "statistic": {"name": "gated_share", "value": 0.95},
    "text": "No row whose Employment is Student or Retired has a value of JobSat.",
}
GOOD = (
    "JobSat is empty when Employment is Student or Retired, probably because it asks only people "
    "with a job."
)


@pytest.fixture
def state(tmp_path):
    ctx, ws = prepared(tmp_path)
    meanings(ws)
    put(
        ws,
        "question_map",
        [{"column": "JobSat", "kind": "outcome"}, {"column": "Employment", "kind": "exposure"}],
    )
    put(ws, "findings", [GATE])
    return ctx, ws


def explain(state, **args: Any) -> dict[str, Any]:
    ctx, ws = state
    return call(ctx, ws, "explain_finding", **{"finding": GATE["id"], "explanation": GOOD, **args})


def test_the_description_holds_every_rule_word_for_word_and_an_example():
    held = next(t for t in dataset_tools() if t.tool.name == "explain_finding")
    for rule in gaps.RULES:
        assert f"- {rule.text}" in held.tool.description
    assert "Example: explain_finding(" in held.tool.description


def test_the_arguments_offer_only_the_findings_that_are_open(state):
    _, ws = state
    assert _schema(ws)["properties"]["finding"]["enum"] == [GATE["id"]]
    assert explain(state)["check"] == "accepted"
    assert "enum" not in _schema(ws)["properties"]["finding"]  # none is open any more


def test_a_sentence_that_matches_is_kept_on_the_finding_and_meets_the_goal(state):
    _, ws = state
    assert gaps.check_gap_readings(ws).ok is False
    result = explain(state)
    assert result["ok"] is True and result["check"] == "accepted"
    (stored,) = findings_of(ws)
    assert stored["explanation"] == GOOD and gaps.READING in stored["text"]
    assert gaps.check_gap_readings(ws).ok is True


def test_each_way_to_break_the_match_comes_back_with_the_rule_and_the_fix(state):
    broken = {
        "a finding that is not a gap": {"finding": "screen:other"},
        "a column left out": {"explanation": "It is empty when Student or Retired, as asked."},
        "a level left out": {"explanation": GOOD.replace(" or Retired", "")},
        "a new number": {"explanation": GOOD.replace("people", "38 people")},
        "no period": {"explanation": GOOD.rstrip(".")},
        "too long": {"explanation": GOOD + " " + "x" * gaps.MAX_EXPLANATION + "."},
    }
    for label, args in broken.items():
        result = explain(state, **args)
        assert "error" in result and result["check"] and result["next"], label
    assert (
        "screen:gated_missing:JobSat:Employment" in explain(state, finding="screen:other")["error"]
    )
    assert findings_of(state[1])[0].get("explanation") is None


def test_only_a_gap_that_accounts_for_the_empty_cells_is_a_goal(state):
    ctx, ws = state
    put(ws, "findings", [{**GATE, "statistic": {"name": "gated_share", "value": 0.5}}])
    check = gaps.check_gap_readings(ws)
    assert check.ok and check.not_applicable


def test_the_reading_survives_a_new_screening(state):
    _, ws = state
    explain(state)
    again = gaps.with_reading(ws, Finding.model_validate(GATE))
    assert again.explanation == GOOD and again.text.startswith(GATE["text"])
    assert (
        gaps.with_reading(ws, Finding.model_validate({**GATE, "columns": ["A", "B"]})).explanation
        == ""
    )


def test_the_limit_of_a_pair_carries_the_reading_of_a_gated_column():
    from logos_dataset.data import pair_fitness

    finding = Finding.model_validate({**GATE, "explanation": GOOD})
    facts = SimpleNamespace(findings=[finding])
    said = pair_fitness._empty_cell_kinds(["JobSat", "Age"], facts)
    assert said == [f"JobSat: a model reads its empty cells as follows: {GOOD}"]
    plain = SimpleNamespace(findings=[Finding.model_validate(GATE)])
    assert pair_fitness._empty_cell_kinds(["JobSat"], plain) == []


def _other(column: str, by: str) -> dict[str, Any]:
    return {
        **GATE,
        "id": f"screen:gated_missing:{column}:{by}",
        "columns": [column, by],
        "text": f"No row whose {by} is Student or Retired has a value of {column}.",
    }


def test_a_gap_that_leaves_the_question_alone_needs_no_reading(state):
    _, ws = state
    put(ws, "findings", [GATE, _other("Bonus", "Pay")])
    assert [g["id"] for g in gaps.gates(ws)] == [GATE["id"]]
    assert gaps.open_ids(ws) == [GATE["id"]]
    assert explain(state, finding=_other("Bonus", "Pay")["id"])["check"] != "accepted"


def test_only_the_gaps_of_the_highest_impact_are_read(state):
    _, ws = state
    put(ws, "limits", {**(ws.get("limits") or {}), "top_findings": 1})
    heavy = {**GATE, "counts": {"n_missing": 40, "n_closed": 190, "n_rows": 200}}
    light = _other("Employment", "JobSat")
    put(ws, "findings", [light, heavy])
    assert [g["id"] for g in gaps.gates(ws)] == [GATE["id"]]
    assert gaps.check_gap_readings(ws).ok is False


@pytest.fixture
def tested_state(tmp_path):
    import io

    import pandas as pd

    from tests.support import pair

    frame = pd.read_csv(io.BytesIO(pair.primary_csv()))
    frame["Studies"] = ["yes" if e == "Not employed" else "no" for e in frame["Employment"]]
    ctx, ws = prepared(tmp_path, primary=frame.to_csv(index=False).encode())
    meanings(ws)
    gate = {
        **GATE,
        "id": "screen:gated_missing:RemoteWork:Employment",
        "columns": ["RemoteWork", "Employment"],
        "levels": ["Not employed"],
        "text": "No row whose Employment is Not employed has a value of RemoteWork.",
    }
    put(ws, "question_map", [{"column": "RemoteWork", "kind": "exposure"}])
    put(ws, "findings", [gate])
    return ctx, ws, gate


SAID = "RemoteWork is empty when Employment is Not employed, probably because it asks only workers."


def test_a_test_the_table_supports_is_kept_with_counts_code_made(tested_state):
    ctx, ws, gate = tested_state
    result = call(
        ctx,
        ws,
        "explain_finding",
        finding=gate["id"],
        explanation=SAID,
        test={"column": "Studies", "levels": ["yes"]},
    )
    assert result["check"] == "accepted" and result["tested"] == "supported"
    assert result["rows"] == 120 and result["filled"] == 0
    (stored,) = findings_of(ws)
    assert "model, tested: 120 rows hold yes of Studies" in stored["text"]
    assert "confirmed" in stored["text"] and "not confirmed" in stored["text"]


def test_a_test_the_table_does_not_support_keeps_nothing_and_says_the_numbers(tested_state):
    ctx, ws, gate = tested_state
    result = call(
        ctx,
        ws,
        "explain_finding",
        finding=gate["id"],
        explanation=SAID,
        test={"column": "Studies", "levels": ["no"]},
    )
    assert "error" in result and "not supported: 480 of the 480 rows" in result["error"]
    assert gaps.readings(ws) == {}
    assert findings_of(ws)[0].get("explanation") is None


def test_a_test_may_not_read_the_outcome_or_a_column_of_the_gap(tested_state):
    ctx, ws, gate = tested_state
    put(ws, "outcome", {"column": "JobSat"})
    for column in ("JobSat", "Employment", "Nothing"):
        result = call(
            ctx,
            ws,
            "explain_finding",
            finding=gate["id"],
            explanation=SAID,
            test={"column": column, "levels": ["x"]},
        )
        assert "error" in result and result["next"], column
