"""replace_check corrects a proposed check whose rule is wrong; the old check stops standing, so no
recipe step cuts by it, and a value of a question variable is never cut."""

import pandas as pd
import pytest
from logos_tables.recipe import RecipeStep

from logos_dataset import derived
from logos_dataset.data.recipe import recipe_refusal
from tests.support import call, confirmed, one_check, one_row, prepared, stated


@pytest.fixture
def state(tmp_path):
    return prepared(tmp_path)


def _pay(ws) -> dict:
    return next(v for v in ws.get("data_card")["variables"] if v["name"] == "Pay")["summary"]


def _a_check(ws, name="top", cut=1):
    high = _pay(ws)["max"] - cut
    return {
        "kind": "range",
        "columns": ["Pay"],
        "params": {"max": high},
        "id": name,
        "source_mark": "model",
    }


def _replace(ctx, ws, replaces, **check):
    return call(ctx, ws, "replace_check", replaces=replaces, check=check)


def _ids(ws):
    return [c["id"] for c in ws.get("data_checks")["checks"]]


def test_a_proposed_check_is_replaced_and_the_old_one_stops_standing(state):
    ctx, ws = state
    assert one_check(ctx, ws, **_a_check(ws))["ok"]
    new = {**_a_check(ws, name="", cut=0), "id": None}
    result = _replace(ctx, ws, "top", **new)
    assert result["ok"] and result["replaced"] == "top" and result["check_id"] == "range:Pay"
    assert "top" not in _ids(ws) and "range:Pay" in _ids(ws)
    assert "top" not in ws.get("data_checks")["runs"]
    assert {c.id for c in derived.all_checks(ws)} & {"top", "range:Pay"} == {"range:Pay"}
    assert not any(a["id"] == "check:top" for a in ws.get("anomalies") or [])


def test_a_corrected_check_with_the_default_name_gets_a_new_number(state):
    ctx, ws = state
    first = {**_a_check(ws), "id": None}
    assert one_check(ctx, ws, **first)["ok"]
    result = _replace(ctx, ws, "range:Pay", **{**_a_check(ws, cut=0), "id": None})
    assert result["check_id"] == "range:Pay#2"
    assert "range:Pay" not in {c.id for c in derived.all_checks(ws)}


def test_only_a_proposed_check_can_be_replaced(state):
    ctx, ws = state
    assert one_row(ctx, ws, column="Pay", min=1, max=1_000_000, rule_source="model")["ok"]
    result = _replace(ctx, ws, "range:Pay", **_a_check(ws, name="other"))
    assert "error" in result and "comes from the dictionary" in result["error"]
    result = _replace(ctx, ws, "no_such_check", **_a_check(ws, name="other"))
    assert "error" in result and "no check named" in result["error"]


def test_a_replacement_that_states_the_same_rule_or_a_taken_id_is_refused(state):
    ctx, ws = state
    check = _a_check(ws)
    assert one_check(ctx, ws, **check)["ok"]
    assert "same rule" in _replace(ctx, ws, "top", **check)["error"]
    assert "exists" in _replace(ctx, ws, "top", **_a_check(ws, name="top", cut=0))["error"]


def test_a_replacement_that_reads_no_row_withdraws_nothing(tmp_path):
    filled = [float(i) for i in range(300)]
    empty = [None] * 300
    frame = pd.DataFrame({"a": filled + empty, "b": empty + filled, "c": (filled + filled)[::-1]})
    ctx, ws = prepared(tmp_path, validation=False, primary=frame.to_csv(index=False).encode())
    rule = {
        "kind": "range",
        "columns": ["a"],
        "params": {"max": 290.0},
        "id": "book",
        "source_mark": "codebook",
        "quote": stated(ws, 290.0),
    }
    assert one_check(ctx, ws, **rule)["ok"]
    confirmed(ctx, ws, "book")
    cut = {"kind": "set_invalid_missing", "column": "a", "cites": "check:book", "check_id": "book"}
    assert call(ctx, ws, "write_recipe_step", **cut)["ok"]
    recipe = ws.get("cleaning_recipe")
    blind = {
        "kind": "not_greater",
        "columns": ["a", "b"],
        "params": {},
        "id": "blind",
        "source_mark": "model",
    }
    result = _replace(ctx, ws, "book", **blind)
    assert "error" in result and "no row" in result["error"]
    assert ws.get("cleaning_recipe") == recipe
    assert "book" in _ids(ws) and "blind" not in _ids(ws)


def test_a_replacement_of_a_question_variable_leaves_its_values_uncut(state):
    ctx, ws = state
    assert one_check(ctx, ws, **_a_check(ws))["ok"]
    assert _replace(ctx, ws, "top", **_a_check(ws, name="new", cut=2))["ok"]
    step = RecipeStep(kind="set_invalid_missing", column="Pay", cites="check:new", check_id="new")
    known = {"check:new"}
    assert recipe_refusal(step, known, {"Pay": "none"}, {}) is None  # positive control
    assert "question" in (recipe_refusal(step, known, {"Pay": "outcome"}, {}) or "")
