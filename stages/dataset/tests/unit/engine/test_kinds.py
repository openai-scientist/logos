"""A model names the kind of a column; code keeps the limits of each kind, checks that the kind
fits the values and, when few values lie outside, sets them to missing with a step that can be
undone. A question variable keeps its values and gets a sensitivity request."""

from __future__ import annotations

import io

import pandas as pd
import pytest

from logos_dataset import derived, describe, handoff, items, kinds, mapping, screen
from logos_dataset.data.kind_library import BY_NAME
from logos_dataset.tools import dataset_tools, dictionary
from logos_dataset.tools.kinds import RULES
from logos_dataset.workspace import put, question_rows
from tests.support import call, mapped, meanings, pair, per_batch, prepared

AGES = [20 + (i % 40) for i in range(600)]


def _frame(**columns):
    frame = pd.read_csv(io.BytesIO(pair.primary_csv()))
    for name, values in columns.items():
        frame[name] = values
    return frame.to_csv(index=False).encode()


@pytest.fixture
def state(tmp_path):
    ages = list(AGES)
    ages[3] = ages[7] = 250  # two of 600 values: under one percent
    ctx, ws = prepared(tmp_path, primary=_frame(Age=ages, Score=ages))
    meanings(ws)
    return ctx, ws


def _filled(ctx, ws, column):
    """How many rows of the table the recipe leaves hold a value of ``column``."""
    answer = derived.complete_counts(ctx, ws, derived.recipe_of(ws), [[column]], min_cell=1)
    return answer["complete"][0]


def _steps(ws):
    return [s for s in derived.recipe_steps(ws) if (s.check_id or "").startswith("kind:")]


def test_an_age_of_250_is_set_to_missing_by_a_step_of_code_and_the_undo_brings_it_back(state):
    ctx, ws = state
    kinds.store(ctx, ws, {"Age": "age_years", "Score": "rating"})
    record = kinds.records(ws)["Age"]
    assert record["fit"] and record["fix"] == "applied" and record["failing"] == 2
    assert record["limits"]["max"] == BY_NAME["age_years"].high
    (step,) = _steps(ws)
    assert (step.kind, step.column, step.check_id) == ("set_invalid_missing", "Age", "kind:Age")
    check = next(c for c in ws.get("data_checks")["checks"] if c["id"] == "kind:Age")
    assert check["source_mark"] == "registry"
    # the control: the same values in a column of another kind are not touched
    assert kinds.records(ws)["Score"]["fix"] == "none"
    assert not any(s.column == "Score" for s in derived.recipe_steps(ws))
    assert items.check_cleaning_recipe(ws).ok, items.check_cleaning_recipe(ws).reason
    assert (_filled(ctx, ws, "Age"), _filled(ctx, ws, "Score")) == (598, 600)
    assert any("Age (age_years)" in line for line in kinds.lines(ws))
    assert "## Values code changed by itself" in handoff.build_data_card_markdown(ws)

    result = call(ctx, ws, "undo_kind_fix", column="Age")
    assert result["check"] == "accepted"
    assert _steps(ws) == [] and kinds.records(ws)["Age"]["fix"] == "undone"
    assert _filled(ctx, ws, "Age") == 600
    anomaly = next(a for a in ws.get("anomalies") if a["id"] == "check:kind:Age")
    assert anomaly["kind"] == "plausibility"  # a reading now: the values stay


def test_undo_of_a_column_code_did_not_change_is_refused_with_the_rule_and_the_fix(state):
    ctx, ws = state
    kinds.store(ctx, ws, {"Age": "age_years"})
    result = call(ctx, ws, "undo_kind_fix", column="Score")
    assert result["check"] == RULES[0].text and "Age" in result["error"] and result["next"]
    held = next(t for t in dataset_tools() if t.tool.name == "undo_kind_fix")
    assert f"- {RULES[0].text}" in held.tool.description


def test_a_column_with_more_values_outside_than_code_may_change_keeps_them_and_is_a_finding(
    tmp_path,
):
    ages = [250 if i % 20 == 0 else a for i, a in enumerate(AGES)]  # five percent
    ctx, ws = prepared(tmp_path, primary=_frame(Age=ages))
    meanings(ws)
    kinds.store(ctx, ws, {"Age": "age_years"})
    record = kinds.records(ws)["Age"]
    assert not record["fit"] and "another unit" in record["reason"]
    assert _steps(ws) == []
    finding = next(f for f in ws.get("findings") if f["id"] == "kind_misfit:Age")
    assert finding["counts"]["failing"] == 30 and "another unit" in finding["text"]


def test_a_kind_that_does_not_fit_the_values_is_refused(state):
    ctx, ws = state
    kinds.store(ctx, ws, {"Pay": "age_years", "Employment": "count", "Age": "date"})
    held = kinds.records(ws)
    assert not held["Pay"]["fit"]  # a salary is no age: most values lie above any age
    assert not held["Employment"]["fit"] and "does not hold numbers" in held["Employment"]["reason"]
    assert not held["Age"]["fit"] and "dates" in held["Age"]["reason"]
    assert _steps(ws) == []


def test_an_outcome_keeps_its_values_and_asks_for_the_analysis_both_ways(tmp_path):
    jobs = [1 + (i % 10) for i in range(600)]
    jobs[5] = 150  # one value above the scale of a percent
    ctx, ws = prepared(tmp_path, primary=_frame(JobSat=jobs))
    mapped(ctx, ws)
    assert {r["column"] for r in question_rows(ws) if r["kind"] == "outcome"} == {"JobSat"}
    kinds.store(ctx, ws, {"JobSat": "percent"})
    assert kinds.records(ws)["JobSat"]["fix"] == "applied"
    assert _steps(ws) == []  # the main version cuts no value of the question
    (request,) = [r for r in derived.sensitivity_requests(ws) if r.id == "kind:JobSat"]
    assert request.rule == {"kind": "range", "params": {"min": 0, "max": 100}}
    assert request.kind == "unconfirmed_rule"
    # code changed no value, so there is nothing to undo and the request cannot be dropped
    assert "JobSat" not in kinds.undoable(ws)
    assert call(ctx, ws, "undo_kind_fix", column="JobSat")["check"] != "accepted"
    assert any(r.id == "kind:JobSat" for r in derived.sensitivity_requests(ws))


def test_a_column_that_becomes_an_exposure_loses_the_step_and_gets_the_request(state):
    ctx, ws = state
    kinds.store(ctx, ws, {"Age": "age_years"})
    assert len(_steps(ws)) == 1
    put(
        ws,
        "dictionary",
        [{**r, "role": "exposure"} if r["column"] == "Age" else r for r in ws.get("dictionary")],
    )
    put(ws, "question_map", [{"column": "Age", "kind": "exposure"}])
    kinds.settle(ctx, ws)
    assert _steps(ws) == []
    assert any(r.id == "kind:Age" for r in derived.sensitivity_requests(ws))


def test_a_number_a_model_writes_never_becomes_a_limit(state, monkeypatch):
    ctx, ws = state

    def batch(ctx, client, card, names, notes, log):
        for name in names:
            v = next(x for x in card["variables"] if x["name"] == name)
            v["description"] = "ages from 0 to 300 years" if name == "Age" else "a column"
            log.answered.add(name)
            log.time_axes[name] = "unknown"
            if name == "Age":
                log.kinds[name] = "age_years"

    monkeypatch.setattr(mapping, "draft", lambda c, w: None)  # the map draft is a model call
    monkeypatch.setattr(describe, "describe_batches", per_batch(batch))
    monkeypatch.setattr(describe, "dataset_fields", lambda *a, **k: None)
    monkeypatch.setattr(dictionary, "with_lead_feedback", lambda notes, ctx: notes)
    ctx.llm = lambda role: None
    rows = [{**r, "meaning": ""} if r["column"] == "Age" else r for r in ws.get("dictionary")]
    put(ws, "dictionary", rows)
    call(ctx, ws, "describe_columns", columns=["Age"])
    check = next(c for c in ws.get("data_checks")["checks"] if c["id"] == "kind:Age")
    assert check["params"] == {"min": 0, "max": BY_NAME["age_years"].high}
    snapshot = handoff.build_snapshot(ws)
    row = next(r for r in snapshot.dictionary if r["column"] == "Age")
    assert row["semantic_type"] == "age_years"


def test_a_kind_outside_the_list_is_refused_by_the_rule_the_prompt_prints():
    v = {"name": "Age", "type": "numeric", "measure": "scale", "kind": "single", "flags": []}
    assert "semantic_type" in describe.field_errors(v, {"name": "Age", "semantic_type": "height"})
    assert describe.field_errors(v, {"name": "Age", "semantic_type": "age_years"}) == {}
    rule = dict(describe.FIELD_RULES)["semantic_type"]
    assert "age_years" in rule.text and rule in describe.CALL.rules


def _waits(ws, monkeypatch) -> list[tuple[str, ...]]:
    """The calls that wait for the screening, each with the recipe steps stored at that moment."""
    waited: list = []
    monkeypatch.setattr(
        kinds,
        "wait_for_derived",
        lambda names: waited.append((tuple(names), len(derived.recipe_steps(ws)))),
    )
    return waited


def test_a_settle_with_no_step_to_change_does_not_wait_for_the_screening(state, monkeypatch):
    ctx, ws = state
    assert ws.get("cleaning_recipe") is not None  # a recipe stands, so settle has work to look at
    waited = _waits(ws, monkeypatch)
    kinds.settle(ctx, ws)
    # the screening reads the recipe, so only a write to it needs the screening to be done
    assert waited == []


def test_a_settle_that_changes_the_recipe_waits_for_the_screening_before_it_writes(
    state, monkeypatch
):
    ctx, ws = state
    waited = _waits(ws, monkeypatch)
    kinds.store(ctx, ws, {"Age": "age_years"})
    assert waited == [((screen.DERIVED,), 0)]  # one wait, with the step not yet stored
    assert len(_steps(ws)) == 1
    kinds.settle(ctx, ws)  # the step stands: nothing left to write, so nothing to wait for
    assert len(waited) == 1
