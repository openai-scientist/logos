"""A count between 1 and the minimum cell minus 1 reaches no model; code keeps the true count."""

from __future__ import annotations

import json

import pytest
from logos_engine.harness import Actor
from logos_engine.harness.loop import _builtins, _ReadArgs

from logos_dataset import engine
from logos_dataset.workspace import put, put_anomalies
from tests.support import prepared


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
