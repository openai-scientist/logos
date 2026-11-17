"""An answer computed in the engine passes the output firewall before a model can see it."""

import json

import pytest
from logos_engine import StepError
from logos_tables import ops
from logos_tables.firewall import WITHHELD

from logos_dataset import handoff, screen, tables
from logos_dataset.workspace import PRIMARY, put
from tests.support import as_researcher, mapped, prepared

TOKEN = "Zq7-cell-token-4417"
MEASUREMENT_ANOMALIES = {"near_copy", "scale_shift", "unit_break", "mixed_unit"}


def test_a_clean_answer_passes_unchanged(tmp_path):
    ctx, ws = prepared(tmp_path, validation=False)
    found = tables.ask_one(ctx, ws, PRIMARY, "hash")
    assert "hash" in found and WITHHELD not in json.dumps(found)


def test_an_answer_that_holds_a_cell_is_withheld(tmp_path, monkeypatch):
    ctx, ws = prepared(tmp_path, validation=False)
    leaking = {"rows": 3, "first": TOKEN}
    monkeypatch.setitem(ops.OPS, "hash", lambda _frame, _args: leaking)
    # positive control: the token is in the raw answer the op writes
    assert TOKEN in json.dumps(ops.OPS["hash"](None, {}))
    with pytest.raises(StepError) as raised:
        tables.ask_one(ctx, ws, PRIMARY, "hash")
    assert raised.value.code == "TABLE_ANSWER_WITHHELD"
    assert TOKEN not in str(raised.value)


def test_a_withheld_answer_from_the_runner_stops_a_caller_with_a_step_error(tmp_path, monkeypatch):
    ctx, ws = prepared(tmp_path, validation=False)
    source = {"id": PRIMARY, "location": "local", "filename": "survey.csv"}
    monkeypatch.setattr(tables, "sources_of", lambda _ws: [source])
    monkeypatch.setattr(tables.local, "table", lambda _ctx, _ask: [{"error": WITHHELD}])
    with pytest.raises(StepError) as raised:
        tables.ask_one(ctx, ws, PRIMARY, "hash")
    assert raised.value.code == "TABLE_ANSWER_WITHHELD"


@pytest.mark.parametrize("op", ["missingness", "text_variants"])
def test_the_prelude_goes_on_without_a_withheld_anomaly_answer_and_records_a_gap(
    tmp_path, monkeypatch, op
):
    monkeypatch.setitem(ops.OPS, op, lambda _frame, _args: {"first": TOKEN})
    # positive control: the token is in the raw answer the op writes
    assert TOKEN in json.dumps(ops.OPS[op](None, {}))
    _ctx, ws = prepared(tmp_path, validation=False)
    card = ws.get("data_card")
    assert any(op in gap and "withheld" in gap for gap in card["gaps"])
    assert TOKEN not in json.dumps(card) and TOKEN not in json.dumps(ws.get("anomalies"))


def _unchecked(ws) -> list[str]:
    return [s["check_id"] for s in ws.get("skipped_checks")]


def test_a_withheld_missingness_answer_marks_the_measurement_anomalies_unchecked(
    tmp_path, monkeypatch
):
    monkeypatch.setitem(ops.OPS, "missingness", lambda _frame, _args: {"first": TOKEN})
    ctx, ws = prepared(tmp_path, validation=False)
    assert set(_unchecked(ws)) >= MEASUREMENT_ANOMALIES
    with as_researcher():
        mapped(ctx, ws)
    screen.record(ws, {"screening": {"findings": [], "not_applicable": []}})
    assert set(_unchecked(ws)) >= MEASUREMENT_ANOMALIES  # a new screening too
    put(ws, "findings", [])  # a finding of the fixture limits the pair before the unknown is read
    measurement = handoff.build_snapshot(ws).pair_fitness[0].measurement
    assert measurement.status == "unknown" and "near_copy" in measurement.reason


@pytest.mark.parametrize("op", ["quality", "keys", "hash"])
def test_the_prelude_ends_the_stage_when_an_answer_it_stands_on_is_withheld(
    tmp_path, monkeypatch, op
):
    monkeypatch.setitem(ops.OPS, op, lambda _frame, _args: {"first": TOKEN})
    with pytest.raises(StepError) as raised:
        prepared(tmp_path, validation=False)
    assert raised.value.code == "TABLE_ANSWER_WITHHELD"
    assert TOKEN not in str(raised.value)
