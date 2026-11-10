"""The screening of the primary table: the prelude publishes it, knowing the outcome screens it
again without reading the outcome, and each older anomaly is a finding too."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from logos_engine.harness import bound_workspace
from logos_tables.firewall import WITHHELD

from logos_dataset import screen, tables
from logos_dataset.handoff import build_snapshot
from logos_dataset.workspace import findings_of, put, put_anomalies
from tests.support import meanings, one_check, prepared, stated


def _table() -> pd.DataFrame:
    """``z`` is missing where the outcome ``y`` is high and ``w`` where the exposure ``x`` is."""
    rng = np.random.default_rng(11)
    frame = pd.DataFrame({name: rng.normal(size=800) for name in "xyzw"})
    frame.loc[frame["y"] > 0.5, "z"] = np.nan
    frame.loc[frame["x"] > 0.5, "w"] = np.nan
    return frame


def _prepared(folder, frame: pd.DataFrame):
    return prepared(folder, validation=False, primary=frame.to_csv(index=False).encode())


def _with_question(ws) -> None:
    rows = [
        {"kind": "exposure", "column": "x"},
        {"kind": "covariate", "column": "w"},
        {"kind": "covariate", "column": "made_by_the_recipe"},
        {"kind": "outcome", "column": "y"},
    ]
    put(ws, "question_map", rows)
    put(ws, "outcome", {"column": "y", "question_id": None, "concerns": []})


def _serving(monkeypatch, frame: pd.DataFrame) -> None:
    monkeypatch.setattr(tables, "read_table", lambda _ctx, _id, _kept=None: frame)


def _missing_models(ws) -> list[list[str]]:
    return [f["columns"] for f in findings_of(ws) if f["check_id"] == "missing_model"]


def _snapshot(ws) -> dict:
    with bound_workspace(ws):
        return build_snapshot(ws).model_dump(mode="json", by_alias=True)


def test_the_prelude_publishes_the_findings_of_the_screening(tmp_path):
    _, ws = _prepared(tmp_path, _table())
    found = _snapshot(ws)["findings"]
    assert {"little_mcar", "missing_model"} <= {f["check_id"] for f in found}
    model = next(f for f in found if f["check_id"] == "missing_model" and f["columns"][0] == "w")
    assert model["id"] == screen.finding_id("missing_model", model["columns"])
    assert model["category"] == "completeness" and model["severity"] == "major"
    assert model["statistic"]["name"] == "missing_auc"


def test_a_column_whose_missing_rows_others_tell_apart_is_also_an_anomaly(tmp_path):
    _, ws = _prepared(tmp_path, _table())
    anomalies = {a["id"]: a for a in ws.get("anomalies")}
    note = next(a for a in anomalies.values() if a["id"].startswith("missing:w:by:"))
    assert note["kind"] == "structured_missingness" and note["columns"][0] == "w"
    assert note["text"].strip()
    assert note["id"] not in {f["id"] for f in findings_of(ws)}


def test_knowing_the_outcome_takes_its_values_out_of_the_checks_between_columns(
    tmp_path, monkeypatch
):
    frame = _table()
    ctx, ws = _prepared(tmp_path, frame)
    assert any(c[0] == "z" and "y" in c for c in _missing_models(ws))  # it read y as a measurement
    assert any(a["id"] == "missing:z:by:y" for a in ws.get("anomalies"))
    _with_question(ws)
    _serving(monkeypatch, frame)
    screen.refresh(ctx, ws)
    assert not [c for c in _missing_models(ws) if "y" in c[1:]]
    assert any(c[0] == "w" and "x" in c for c in _missing_models(ws))
    assert not any(a["id"] == "missing:z:by:y" for a in ws.get("anomalies"))


@pytest.mark.parametrize(("column", "changes"), [("y", False), ("x", True)])
def test_shuffling_the_outcome_changes_no_finding_and_shuffling_a_column_does(
    tmp_path, monkeypatch, column, changes
):
    frame = _table()
    ctx, ws = _prepared(tmp_path, frame)
    _with_question(ws)
    _serving(monkeypatch, frame)
    screen.refresh(ctx, ws)
    before = findings_of(ws)
    shuffled = frame.assign(**{column: np.random.default_rng(5).permutation(frame[column])})
    _serving(monkeypatch, shuffled)
    screen.refresh(ctx, ws)
    assert (findings_of(ws) != before) is changes


def test_the_question_map_gives_the_outcomes_and_positivity_of_the_columns_the_table_has(
    tmp_path, monkeypatch
):
    frame = _table()
    ctx, ws = _prepared(tmp_path, frame)
    _with_question(ws)
    _serving(monkeypatch, frame)
    asked = []
    real = tables.answered

    def spy(run, held, source, calls, recipe=None):
        asked.extend(calls)
        return real(run, held, source, calls, recipe)

    monkeypatch.setattr(tables, "answered", spy)
    screen.refresh(ctx, ws)
    (call,) = asked
    assert call.args["outcomes"] == ["y"]
    assert call.args["positivity"] == [{"exposure": "x", "covariates": ["w"]}]


def test_a_finding_id_is_the_same_each_time_and_no_column_name_can_forge_another():
    assert screen.finding_id("c", ["a", "b"]) == screen.finding_id("c", ["a", "b"])
    assert screen.finding_id("c", ['a", "b']) != screen.finding_id("c", ["a", "b"])


def test_an_anomaly_becomes_a_finding_of_its_id_and_category(tmp_path):
    _, ws = prepared(tmp_path)
    put_anomalies(
        ws,
        [
            {"id": "code:a:1", "kind": "suspect_code", "columns": ["a"], "counts": {"n_rows": 2}},
            {"id": "near_copy:a+b", "kind": "near_copy", "columns": ["a", "b"]},
        ],
    )
    found = {f["id"]: f for f in findings_of(ws)}
    assert found["code:a:1"]["check_id"] == "suspect_code"
    assert found["code:a:1"]["category"] == "conformance"
    assert found["code:a:1"]["counts"] == {"n_rows": None}  # fewer rows than the smallest cell
    assert found["near_copy:a+b"]["category"] == "plausibility"


def test_a_rule_a_model_states_does_not_erase_the_finding_of_a_rule_with_a_source(tmp_path):
    ctx, ws = prepared(tmp_path)
    meanings(ws)
    pay = {"kind": "range", "columns": ["Pay"], "params": {"min": 1000, "max": 1_000_000}}
    assert one_check(ctx, ws, source_mark="codebook", quote=stated(ws, 1000, 1_000_000), **pay)[
        "ok"
    ]
    levels = {"kind": "levels", "columns": ["Employment"], "params": {"allowed": ["Employed"]}}
    one_check(ctx, ws, source_mark="model", **levels)
    found = {f["id"]: f for f in findings_of(ws)}
    assert found["check:range:Pay"]["check_id"] == "validity"
    assert found["check:levels:Employment"]["check_id"] == "levels:Employment"


def test_a_check_that_could_not_judge_is_published_with_its_reason(tmp_path):
    frame = pd.DataFrame({name: range(100) for name in ("a", "b")})
    _, ws = _prepared(tmp_path, frame)
    skipped = ws.get(screen.SKIPPED_CHECKS)
    assert {s["check_id"] for s in skipped} >= {"little_mcar"}
    assert set(skipped[0]) == {"check_id", "columns", "reason"}
    assert _snapshot(ws)["skipped_checks"] == skipped


def test_a_screening_that_found_every_check_applicable_is_an_empty_list_not_none(tmp_path):
    _, ws = prepared(tmp_path)
    screen.record(ws, {"screening": {"findings": [], "not_applicable": []}})
    assert ws.get(screen.SKIPPED_CHECKS) == []
    assert "skipped_checks" not in _snapshot(ws)


def test_a_withheld_answer_leaves_no_finding_of_it_and_the_skipped_checks_at_none(
    tmp_path, monkeypatch
):
    real = tables.answered

    def withheld(run, held, source, calls, recipe=None):
        answers = real(run, held, source, calls, recipe)
        return [
            {"error": WITHHELD} if c.op == "screening" else a
            for c, a in zip(calls, answers, strict=True)
        ]

    monkeypatch.setattr(tables, "answered", withheld)
    _, ws = _prepared(tmp_path, _table())
    assert ws.get(screen.SKIPPED_CHECKS) is None
    assert not [f for f in findings_of(ws) if f["id"].startswith(screen.PREFIX)]
    assert "skipped_checks" not in _snapshot(ws)


def test_the_card_records_only_a_check_that_broke():
    skipped = [
        {"check_id": "drift", "columns": [], "reason": "check_failed"},
        {"check_id": "little_mcar", "columns": ["a"], "reason": "no_missing_pattern"},
    ]
    (gap,) = screen.card_gaps({"screening": {"not_applicable": skipped}})
    assert "drift" in gap and "check_failed" in gap
    assert screen.card_gaps({"screening": None}) == []
