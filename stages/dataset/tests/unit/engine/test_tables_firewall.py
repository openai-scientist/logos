"""An answer computed in the engine passes the output firewall before a model can see it."""

import json

import numpy as np
import pandas as pd
import pytest
from logos_engine import StepError
from logos_tables import ops
from logos_tables.firewall import WITHHELD
from logos_tables.relations import Rows, _part_rows
from logos_tables.tiers import REFUSED_BEFORE_UNSEAL

from logos_dataset import derived, handoff, screen, tables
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


_FRACTIONS = {"exploration": 0.4, "confirmation": 0.4, "reserve": 0.2}
#: The outcome ``y`` may not exceed 30 where the exposure ``x`` is "a"; the table plants a relation.
_CAP = {
    "id": "cap:y-by-x",
    "kind": "conditional_max",
    "columns": ["y", "x"],
    "params": {"limits": [["a", 30.0]]},
}


def _planted() -> pd.DataFrame:
    rng = np.random.default_rng(7)
    x = rng.choice(["a", "b"], 1200)
    y = np.where(x == "a", rng.normal(50, 10, 1200), rng.normal(10, 10, 1200)).clip(0, None)
    return pd.DataFrame({"rid": np.arange(1200), "x": x, "y": y.round(1)})


def _shuffled_in(frame: pd.DataFrame, rows: dict, part: str) -> pd.DataFrame:
    kept = _part_rows(frame, Rows(**{**rows, "parts": [part]})).index
    where = np.flatnonzero(frame.index.isin(kept))
    values = frame["y"].to_numpy(copy=True)
    values[where] = values[where][np.random.default_rng(3).permutation(len(where))]
    return frame.assign(y=values)


def test_a_check_of_the_outcome_with_the_exposure_answers_from_the_exploration_rows_only(
    tmp_path, monkeypatch
):
    frame = _planted()
    ctx, ws = prepared(tmp_path, validation=False, primary=frame.to_csv(index=False).encode())
    put(
        ws,
        "question_map",
        [{"kind": "exposure", "column": "x"}, {"kind": "outcome", "column": "y"}],
    )
    put(ws, "outcome", {"column": "y", "question_id": None, "concerns": []})
    put(ws, "split", {"fractions": _FRACTIONS, "unit_column": None, "outcomes": ["y"]})
    rows = screen.exploration_rows(ws)

    def runs(table: pd.DataFrame) -> dict:
        monkeypatch.setattr(tables, "read_table", lambda _ctx, _id, _kept=None: table)
        return derived._runs_of(ctx, ws, [_CAP])

    planted = runs(frame)
    assert planted[_CAP["id"]]["failing"] > 0
    # the outcome shuffled among the confirmation rows changes no answer
    assert runs(_shuffled_in(frame, rows, "confirmation")) == planted
    # positive control: shuffled among the exploration rows it does
    assert runs(_shuffled_in(frame, rows, "exploration")) != planted
    # the same check asked of every row is refused, not answered
    (answer,) = tables.answered(ctx, ws, PRIMARY, [tables.call("checks", checks=[_CAP])])
    assert answer == {"error": REFUSED_BEFORE_UNSEAL}


@pytest.mark.parametrize("op", ["quality", "keys", "hash"])
def test_the_prelude_ends_the_stage_when_an_answer_it_stands_on_is_withheld(
    tmp_path, monkeypatch, op
):
    monkeypatch.setitem(ops.OPS, op, lambda _frame, _args: {"first": TOKEN})
    with pytest.raises(StepError) as raised:
        prepared(tmp_path, validation=False)
    assert raised.value.code == "TABLE_ANSWER_WITHHELD"
    assert TOKEN not in str(raised.value)
