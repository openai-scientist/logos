"""A count between 1 and the minimum cell minus 1 reaches no model; code keeps the true count."""

from __future__ import annotations

import copy
import json
import re

import pytest
from logos_engine.harness import Actor
from logos_engine.harness.loop import _builtins, _ReadArgs

from logos_dataset import derived, describe, engine, review, workspace
from logos_dataset.data.fitness import _repeat_reason
from logos_dataset.handoff import build_data_card, build_snapshot
from logos_dataset.tools.common import _range_refusal, rule_refusal
from logos_dataset.workspace import AGENT_VIEWS, put, put_anomalies
from tests.fakes import ScriptedLLM, host
from tests.support import call, meanings, prepared


@pytest.fixture
def state(tmp_path):
    return prepared(tmp_path)


def _read(monkeypatch, ctx, ws, name):
    monkeypatch.setattr(engine, "to_engine_spec", lambda harness: harness)
    read = next(t for t in _builtins(engine.build_spec(), ws, []) if t.name == "read_object")
    return json.loads(read.run(ctx, _ReadArgs(name=name))["value"])


def _anomaly(identifier: str, failing: int) -> dict:
    return {
        "id": identifier,
        "kind": "plausibility",
        "columns": ["Pay"],
        "counts": {"failing": failing, "rows_checked": 900},
        "text": "some rows break the rule",
        "source": "code",
    }


def test_read_object_withholds_a_small_count_of_an_anomaly_and_code_keeps_it(state, monkeypatch):
    ctx, ws = state
    put_anomalies(ws, [_anomaly("check:small", 3), _anomaly("check:large", 7)], "check:")
    shown = {a["id"]: a for a in _read(monkeypatch, ctx, ws, "anomalies")}
    assert shown["check:small"]["counts"] == {"failing": None, "rows_checked": 900}
    assert shown["check:large"]["counts"] == {"failing": 7, "rows_checked": 900}  # positive control
    stored = {a["id"]: a for a in ws.get("anomalies")}
    assert stored["check:small"]["counts"]["failing"] == 3


def test_read_object_withholds_a_small_count_of_a_check_run_and_code_keeps_it(state, monkeypatch):
    ctx, ws = state
    runs = {
        "small": {"failing": 3, "rows_checked": 900, "status": "failed"},
        "large": {"failing": 7, "rows_checked": 900, "status": "failed"},
    }
    put(ws, "data_checks", {"checks": [], "runs": runs}, Actor.code)
    shown = _read(monkeypatch, ctx, ws, "data_checks")["runs"]
    assert shown["small"] == {"failing": None, "rows_checked": 900, "status": "failed"}
    assert shown["large"]["failing"] == 7  # positive control
    assert ws.get("data_checks")["runs"]["small"]["failing"] == 3


def test_every_stored_object_has_a_view_or_is_named_here_as_unreadable():
    objects = set(re.findall(r"``(\w+)``", workspace.__doc__))
    assert {"split", "profile", "public_data"} <= objects  # positive control of the parsing
    assert objects - set(AGENT_VIEWS) == {"documents", "pair_complete"}


def test_read_object_refuses_the_object_that_holds_only_counts_for_code(state, monkeypatch):
    ctx, ws = state
    put(ws, "pair_complete", {"rows": 500, "columns": {"x": 498}}, Actor.code)
    monkeypatch.setattr(engine, "to_engine_spec", lambda harness: harness)
    read = next(t for t in _builtins(engine.build_spec(), ws, []) if t.name == "read_object")
    refused = read.run(ctx, _ReadArgs(name="pair_complete"))
    assert "value" not in refused and "pair_complete" not in refused["objects"]
    assert "profile" in refused["objects"]  # positive control: another object stays listed


@pytest.mark.parametrize(
    ("n_complete", "parts"),
    [(3, {"confirmation": 3}), (997, {"confirmation": 498, "reserve": 499})],
)
def test_read_object_withholds_the_counts_of_a_split_that_name_few_rows(
    state, monkeypatch, n_complete, parts
):
    ctx, ws = state
    split = {"kind": "none", "n_rows": 1000, "n_complete": n_complete, "sizes": parts}
    put(ws, "split", {**split, "parts": parts}, Actor.code)
    shown = _read(monkeypatch, ctx, ws, "split")
    assert (shown["n_complete"], shown["sizes"], shown["parts"]) == (None, {}, {})
    assert ws.get("split")["n_complete"] == n_complete


def test_read_object_keeps_the_counts_of_a_split_with_no_small_count(state, monkeypatch):
    ctx, ws = state
    parts = {"confirmation": 300, "reserve": 200}
    put(ws, "split", {"n_rows": 1000, "n_complete": 500, "sizes": parts, "parts": parts})
    shown = _read(monkeypatch, ctx, ws, "split")
    assert (shown["n_complete"], shown["parts"]) == (500, parts)  # positive control


def test_read_object_withholds_a_share_that_multiplies_back_into_a_small_count(state, monkeypatch):
    ctx, ws = state
    columns = {
        "few_empty": {
            "completeness": {"value": 0.996},
            "validity": {"value": 0.992, "checked": 500},
            "uniqueness": {"value": None, "reason": "few rows"},
        },
        "many_empty": {
            "completeness": {"value": 0.9},
            "validity": {"value": 0.9, "checked": 500},
            "uniqueness": {"value": 0.5},
        },
    }
    quality = {
        "rows": 500,
        "duplicate_rows": 3,
        "unit_candidates": [{"column": "u", "n_units": 40, "n_rows": 497}],
        "columns": columns,
    }
    put(ws, "profile", {"primary": quality}, Actor.code)
    shown = _read(monkeypatch, ctx, ws, "profile")["primary"]
    few, many = shown["columns"]["few_empty"], shown["columns"]["many_empty"]
    assert few["completeness"]["value"] is None and few["validity"]["value"] is None
    assert many == columns["many_empty"]  # positive control
    assert shown["duplicate_rows"] is None
    assert shown["unit_candidates"] == [{"column": "u", "n_units": 40}]
    assert ws.get("profile")["primary"]["duplicate_rows"] == 3


def test_read_object_shows_no_extreme_value_of_an_identifier(state, monkeypatch):
    ctx, ws = state
    summary = {"n_valid": 100, "n_missing": 0, "min": 1001.0, "max": 9981.0, "median": 5000.0}
    variables = [
        {"name": "id", "kind": "identifier", "summary": summary},
        {"name": "age", "kind": "single", "summary": summary},
    ]
    put(ws, "data_card", {"variables": variables}, Actor.code)
    identifier, measured = _read(monkeypatch, ctx, ws, "data_card")["variables"]
    assert identifier["summary"]["min"] is None and identifier["summary"]["max"] is None
    assert measured["summary"] == summary  # positive control


def test_a_refusal_prints_no_extreme_value_of_an_identifier():
    summary = {"median": 500.0, "min": 11.0, "max": 987.0}
    found = {"name": "id", "kind": "identifier", "summary": summary}
    assert "987" not in _range_refusal(found, 600.0, None)
    assert "987" in _range_refusal({**found, "kind": "single"}, 600.0, None)  # positive control


def test_the_published_card_shows_no_extreme_value_of_an_identifier(state):
    _, ws = state
    card = ws.get("data_card")
    numeric = next(v for v in card["variables"] if v["summary"].get("min") is not None)
    numeric["kind"] = "identifier"
    put(ws, "data_card", card, Actor.code)
    published = {v["name"]: v for v in build_data_card(ws)["variables"]}
    assert published[numeric["name"]]["summary"]["min"] is None
    others = [v for v in published.values() if v["name"] != numeric["name"]]
    assert any(v["summary"].get("min") is not None for v in others)  # positive control


def test_the_snapshot_withholds_a_split_with_a_small_part_and_keeps_exact_parts_otherwise(state):
    _, ws = state
    few = {"kind": "none", "n_rows": 1000, "n_complete": 3, "inputs": derived.split_inputs(ws)}
    put(ws, "split", {**few, "sizes": {"confirmation": 3}, "parts": {"confirmation": 3}})
    split = build_snapshot(ws).split
    assert (split["n_complete"], split["sizes"], split["parts"]) == (None, {}, {})
    # execution and the recomputation compare the parts with the rows the draw gives
    parts = {"confirmation": 498, "reserve": 499}
    put(ws, "split", {**few, "n_complete": 997, "sizes": parts, "parts": parts})
    assert build_snapshot(ws).split["parts"] == parts


def test_a_level_count_does_not_rebuild_the_filled_rows_that_are_withheld(state, monkeypatch):
    ctx, ws = state
    values = [{"value": "a", "count": 600}, {"value": "b", "count": 397}]
    wide = [{"value": "a", "count": 500}, {"value": "b", "count": 450}]
    variables = [
        {"name": "x", "summary": {"n_valid": 997, "n_missing": 3}, "values": values},
        {"name": "y", "summary": {"n_valid": 950, "n_missing": 50}, "values": wide},
    ]
    put(ws, "data_card", {"variables": variables}, Actor.code)
    few, many = _read(monkeypatch, ctx, ws, "data_card")["variables"]
    assert [v["count"] for v in few["values"]] == [None, 397]
    assert many["values"] == wide  # positive control


def test_read_object_withholds_one_side_of_a_range_with_the_other(state, monkeypatch):
    ctx, ws = state
    counts = {"failing": 10, "below": 3, "above": 7}
    put_anomalies(ws, [{**_anomaly("check:r", 10), "counts": counts}], "check:")
    shown = {a["id"]: a for a in _read(monkeypatch, ctx, ws, "anomalies")}
    assert shown["check:r"]["counts"] == {"failing": 10, "below": None, "above": None}
    run = {"rows_checked": 500, "failing": 498, "below": 200, "above": 298, "status": "failed"}
    put(ws, "data_checks", {"checks": [], "runs": {"r": run}}, Actor.code)
    seen = _read(monkeypatch, ctx, ws, "data_checks")["runs"]["r"]
    assert (seen["failing"], seen["below"], seen["above"]) == (None, None, None)
    assert seen["rows_checked"] == 500  # positive control


def test_read_object_withholds_the_small_counts_of_keys_and_joins(state, monkeypatch):
    ctx, ws = state
    join = {"left": "primary", "orphans_left": 3, "orphans_right": 40, "match_rate": 0.997}
    open_join = {"left": "primary", "orphans_left": 90, "orphans_right": 40, "match_rate": 0.91}
    model = {
        "tables": [{"source_id": "primary", "rows": 1000, "columns": 2}],
        "keys": [{"source_id": "primary", "column": "id", "missing": 2, "unique": True}],
        "joins": [join, open_join],
    }
    put(ws, "table_model", model, Actor.code)
    shown = _read(monkeypatch, ctx, ws, "table_model")
    assert shown["keys"][0]["missing"] is None
    assert (shown["joins"][0]["orphans_left"], shown["joins"][0]["match_rate"]) == (None, None)
    assert shown["joins"][1] == open_join  # positive control


def test_the_auditor_reads_the_same_views(state):
    ctx, ws = state
    put(ws, "data_card", {"variables": []}, Actor.code)
    split = {"kind": "none", "n_rows": 1000, "n_complete": 3, "sizes": {"confirmation": 3}}
    put(ws, "split", {**split, "parts": {"confirmation": 3}}, Actor.code)
    quality = {"rows": 500, "duplicate_rows": 3, "columns": {}}
    put(ws, "profile", {"primary": quality}, Actor.code)
    seen = review.reviewed(ws)
    assert (seen["split"]["n_complete"], seen["split"]["parts"]) == (None, {})
    assert seen["profile"]["primary"]["duplicate_rows"] is None
    assert review.readable(ws)["profile"]["primary"]["duplicate_rows"] is None
    assert seen["split"]["n_rows"] == 1000  # positive control


def _summary_of(ws, column: str, flags: tuple[str, ...] = (), **summary) -> dict:
    card = copy.deepcopy(ws.get("data_card"))
    variable = next(v for v in card["variables"] if v["name"] == column)
    variable["summary"].update(summary)
    variable["flags"] = [*variable["flags"], *flags]
    put(ws, "data_card", card, Actor.code)
    return variable


def _few_empty(ws) -> dict:
    """``Employment`` with 3 empty cells: its filled rows and its largest level are withheld."""
    card = copy.deepcopy(ws.get("data_card"))
    variable = next(v for v in card["variables"] if v["name"] == "Employment")
    variable["summary"].update(n_valid=597, n_missing=3)
    variable["values"][0]["count"] = 477
    put(ws, "data_card", card, Actor.code)
    return ws.get("data_card")


def test_describe_sends_no_level_count_that_adds_the_filled_rows_back(state):
    _, ws = state
    card = _few_empty(ws)
    llm = ScriptedLLM(describe=lambda c: {"variables": [{"name": "Employment"}]})
    describe.describe_batch(host(llm), llm, card, ["Employment"], "", describe.Log())
    prompt = json.dumps(llm.calls[0].messages)
    assert "120" in prompt  # positive control: the other level still shows its count
    assert "477" not in prompt and "597" not in prompt


def test_a_refused_rule_names_no_level_count_that_adds_the_filled_rows_back(state):
    _, ws = state
    _few_empty(ws)
    reason = rule_refusal(ws, "Employment", "model", levels=["Not employed"])
    assert "Not employed (120 rows)" in reason  # positive control
    assert "477" not in reason and "597" not in reason


@pytest.mark.parametrize(
    ("valid", "missing", "said"),
    [
        (3, 597, "JobSat is missing in most of its rows"),
        (300, 300, "JobSat is missing in 300 of 600 rows"),  # positive control
    ],
)
def test_the_outcome_concern_gives_no_small_count_by_subtraction(state, valid, missing, said):
    ctx, ws = state
    meanings(ws)
    _summary_of(ws, "JobSat", ("high_missing",), n_valid=valid, n_missing=missing)
    found = call(ctx, ws, "define_outcome", column="JobSat")
    assert said in found["concerns"] and said in ws.get("outcome")["concerns"]


def test_the_reason_of_repeated_units_gives_no_row_count_back():
    reason = _repeat_reason({"units": [{"column": "user", "n_units": 40, "n_rows": 997}]})
    assert "user (40 units)" in reason  # positive control: the count of units stays
    assert "997" not in reason


def test_read_object_withholds_both_row_counts_of_a_card_column_when_one_is_small(
    state, monkeypatch
):
    ctx, ws = state
    variables = [
        {"name": "few_empty", "summary": {"n_valid": 897, "n_missing": 3, "n_distinct": 2}},
        {"name": "many_empty", "summary": {"n_valid": 850, "n_missing": 50, "n_distinct": 2}},
    ]
    put(ws, "data_card", {"variables": variables}, Actor.code)
    few, many = _read(monkeypatch, ctx, ws, "data_card")["variables"]
    assert few["summary"] == {"n_valid": None, "n_missing": None, "n_distinct": 2}
    assert many["summary"] == variables[1]["summary"]  # positive control
    assert ws.get("data_card")["variables"][0]["summary"]["n_missing"] == 3
