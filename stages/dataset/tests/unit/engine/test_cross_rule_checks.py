"""Rules between columns that the table suggests: each is a check with its basis, a finding while
nobody confirmed it, and only the researcher makes it effective."""

import pytest
from logos_engine.harness import Actor
from logos_tables.firewall import WITHHELD

from logos_dataset import derived, items
from logos_dataset.workspace import put
from tests.fixtures import pair
from tests.support import as_researcher, call, mapped, meanings, one_check, prepared, with_row

SKIP_ID = "cross:not_asked:Employment+RemoteWork"
ORDER_ID = "cross:not_greater:WorkExp+YearsCode"


def _with_two_answers_of_the_unemployed() -> bytes:
    """The unemployed (every fifth row) skip RemoteWork; two of them answered it anyway."""
    frame = pair.primary_frame()
    unemployed = frame.index[frame["Employment"] == "Not employed"][:2]
    frame.loc[unemployed, "RemoteWork"] = "Remote"
    return frame.to_csv(index=False).encode("utf-8")


@pytest.fixture
def planted(tmp_path):
    ctx, ws = prepared(tmp_path, primary=_with_two_answers_of_the_unemployed())
    mapped(ctx, ws)
    return ctx, ws


@pytest.fixture
def clean(tmp_path):
    ctx, ws = prepared(tmp_path)
    mapped(ctx, ws)
    return ctx, ws


def _rules(ws) -> dict[str, dict]:
    return {r["id"]: r for r in (ws.get("cross_rules") or {}).get("rules", [])}


def test_a_search_the_firewall_withheld_leaves_the_last_rules_and_the_question_going(
    clean, monkeypatch
):
    ctx, ws = clean
    earlier = {"inputs": "another question", "rules": [{"id": "kept"}]}
    put(ws, "cross_rules", earlier, Actor.code)
    asked: list[str] = []

    def withheld(ctx, ws, source_id, calls, recipe=None):
        asked.extend(c.op for c in calls)
        return [{"error": WITHHELD}]

    monkeypatch.setattr(derived.tables, "answered", withheld)
    derived.refresh_cross_rules(ctx, ws)

    assert asked == ["cross_rules"]
    assert ws.get("cross_rules") == earlier


def _entry(ws, check_id):
    return next(c for c in ws.get("data_checks")["checks"] if c["id"] == check_id)


def test_a_question_column_empty_at_a_gate_but_answered_twice_is_a_candidate_rule(planted):
    ctx, ws = planted
    rule = _rules(ws)[SKIP_ID]
    assert (rule["rows"], rule["violations"], rule["params"]) == (
        120,
        2,
        {"levels": ["Not employed"]},
    )
    entry = _entry(ws, SKIP_ID)
    assert (entry["origin"], entry["source_mark"]) == ("code", "data")
    assert ws.get("data_checks")["runs"][SKIP_ID]["failing"] == 2


def test_a_rule_nobody_confirmed_is_a_finding_and_its_text_says_who_found_it(planted):
    _, ws = planted
    anomaly = next(a for a in ws.get("anomalies") if a["id"] == f"check:{SKIP_ID}")
    assert anomaly["kind"] == "plausibility"
    assert "the table itself suggests this rule" in anomaly["text"]
    assert "RemoteWork must be empty when Employment is Not employed" in anomaly["text"]
    assert f"check:{SKIP_ID}" in [f["id"] for f in ws.get("findings")]


def test_the_skip_that_nobody_breaks_is_no_contradiction(clean):
    _, ws = clean
    assert SKIP_ID not in _rules(ws)  # positive control: the same rule with two answers is found


def test_only_the_researcher_makes_a_found_rule_effective(planted):
    ctx, ws = planted
    assert call(ctx, ws, "confirm_rule", check_id=SKIP_ID)["confirmed"] is False
    assert _entry(ws, SKIP_ID)["source_mark"] == "data"
    with as_researcher():
        assert call(ctx, ws, "confirm_rule", check_id=SKIP_ID)["confirmed"] is True
    assert _entry(ws, SKIP_ID)["source_mark"] == "researcher"
    anomaly = next(a for a in ws.get("anomalies") if a["id"] == f"check:{SKIP_ID}")
    assert anomaly["kind"] == "consistency"
    assert "researcher confirmed" in anomaly["text"]
    # a new search keeps what the researcher said
    put(ws, "cross_rules", {**ws.get("cross_rules"), "inputs": None})
    derived.refresh_cross_rules(ctx, ws)
    assert _rules(ws)[SKIP_ID]["confirmed"] is True


def test_a_model_cannot_name_a_check_like_one_that_code_found(planted):
    ctx, ws = planted
    rule = {"kind": "range", "columns": ["Pay"], "params": {"min": 1}, "source_mark": "model"}
    refused = one_check(ctx, ws, **rule, id="cross:mine")
    assert "use another id" in refused["error"]
    assert "cross:mine" not in {c["id"] for c in ws.get("data_checks")["checks"]}
    # positive control: the same rule under an id of its own is kept
    assert one_check(ctx, ws, **rule, id="pay_floor")["ok"]


def test_work_years_above_coding_years_is_found_for_a_question_column(planted):
    ctx, ws = planted
    meanings(ws)
    for column in ("WorkExp", "YearsCode"):
        with_row(ws, column, unit="years")
    rows = [
        *ws.get("question_map"),
        {
            **ws.get("question_map")[0],
            "requirement": "work",
            "kind": "covariate",
            "column": "WorkExp",
        },
    ]
    put(ws, "question_map", rows)
    derived.refresh_order_candidates(ctx, ws)
    rule = _rules(ws)[ORDER_ID]
    assert rule["rows"] == 600 and rule["violations"] == len(range(7, 601, 7))
    assert _entry(ws, ORDER_ID)["source_mark"] == "data"


def test_a_rule_the_table_suggested_does_not_cover_a_question_column(planted):
    ctx, ws = planted
    problem = items.check_data_checks(ws)
    assert not problem.ok
    assert "RemoteWork" in problem.reason.split("no data check covers these question columns")[-1]


def _searches(monkeypatch) -> list:
    """The searches for rules between columns asked from here on."""
    from logos_dataset import tables

    asked: list = []
    real = tables.answered

    def spy(run, held, source, calls, recipe=None):
        asked.extend(c for c in calls if c.op == "cross_rules")
        return real(run, held, source, calls, recipe)

    monkeypatch.setattr(tables, "answered", spy)
    return asked


def test_who_the_question_is_about_searches_no_rule_again(clean, monkeypatch):
    ctx, ws = clean
    asked = _searches(monkeypatch)
    rows = ws.get("question_map")
    who = {**rows[0], "kind": "population", "column": "Employment", "levels": ["Employed"]}
    put(ws, "question_map", [*rows, who])
    derived.refresh_cross_rules(ctx, ws)
    assert asked == []  # a population filter anchors no rule
    covariate = {**rows[0], "kind": "covariate", "column": "Employment"}
    put(ws, "question_map", [*rows, covariate])
    derived.refresh_cross_rules(ctx, ws)
    assert len(asked) == 1  # control: a column the analysis reads is searched
