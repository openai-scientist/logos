"""The screening of the primary table: the prelude publishes it, knowing the outcome screens it
again without reading the outcome, and each older anomaly is a finding too."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from logos_contract import JobResult
from logos_tables.firewall import WITHHELD
from logos_tables.relations import UNKNOWN_COLUMN

from logos_dataset import derived, progress, screen, tables
from logos_dataset.workspace import findings_of, put
from tests.support import asks, prepared


def _table() -> pd.DataFrame:
    """``z`` is missing where the outcome ``y`` is high and ``w`` where the exposure ``x`` is."""
    rng = np.random.default_rng(11)
    frame = pd.DataFrame({name: rng.normal(size=800) for name in "xyzw"})
    frame.loc[frame["y"] > 0.5, "z"] = np.nan
    frame.loc[frame["x"] > 0.5, "w"] = np.nan
    return frame


def _prepared(folder, frame: pd.DataFrame, fresh: bool = False):
    primary = frame.to_csv(index=False).encode()
    ctx, ws = prepared(folder, validation=False, primary=primary, fresh=fresh)
    asks(ws, _question_args()["question"])
    return ctx, ws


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


def test_knowing_the_outcome_takes_its_values_out_of_the_checks_between_columns(
    tmp_path, monkeypatch
):
    frame = _table()
    ctx, ws = _prepared(tmp_path, frame, fresh=True)
    scans = [payload for kind, payload, _ in ctx.emitted if kind == progress.SCAN]
    assert [event for event in scans if event["task"] == "profile"] == [
        {"task": "profile", "state": "running", "actor": "code"},
        {"task": "profile", "state": "completed", "actor": "code", "columns": list("xyzw")},
    ]
    assert any(c[0] == "z" and "y" in c for c in _missing_models(ws))  # it read y as a measurement
    assert any(a["id"] == "missing:z:by:y" for a in ws.get("anomalies"))
    _with_question(ws)
    _serving(monkeypatch, frame)
    before = len(ctx.emitted)
    screen.refresh(ctx, ws)
    start, settled = [payload for kind, payload, _ in ctx.emitted[before:] if kind == progress.SCAN]
    assert start == {"task": "screening", "state": "running", "actor": "code"}
    assert settled == {
        "task": "screening",
        "state": "completed",
        "actor": "code",
        "findings": [
            {"check_id": finding["check_id"], "columns": finding["columns"]}
            for finding in findings_of(ws)
            if finding["id"].startswith(screen.PREFIX)
        ],
    }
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
    # a table with other cells has another hash: that is what makes a refresh read it again
    put(ws, "cleaning_recipe", {**ws.get("cleaning_recipe"), "hash": "the shuffled table"})
    screen.refresh(ctx, ws)
    assert (findings_of(ws) != before) is changes


@pytest.mark.parametrize(
    ("file_order", "occasions", "expected"),
    [
        # the stated occasions order the series, whatever the order of the file
        (["a", "b", "c"], {"a": 1, "b": 2, "c": 3}, ["a", "b"]),
        (["c", "b", "a"], {"a": 1, "b": 2, "c": 3}, ["a", "b"]),
        # control: the same columns in one series with no occasion are no earlier measure
        (["a", "b", "c"], {}, []),
        (["c", "b", "a"], {}, []),
    ],
)
def test_earlier_columns_are_those_of_the_series_with_a_smaller_stated_occasion(
    tmp_path, file_order, occasions, expected
):
    frame = pd.DataFrame({name: np.arange(20.0) for name in file_order})
    _, ws = _prepared(tmp_path, frame)
    rows = [
        {**r, "series": "quantity", **({"occasion": occasions[r["column"]]} if occasions else {})}
        for r in ws.get("dictionary")
    ]
    put(ws, "dictionary", rows)
    found = screen.earlier_columns(ws, ["c"])
    assert {k: sorted(v) for k, v in found.items()} == ({"c": expected} if expected else {})


def test_a_screening_that_found_every_check_applicable_is_an_empty_list_not_none(tmp_path):
    _, ws = prepared(tmp_path)
    screen.record(ws, {"screening": {"findings": [], "not_applicable": []}})
    assert ws.get(screen.SKIPPED_CHECKS) == []


def test_a_withheld_answer_leaves_no_finding_of_it(tmp_path, monkeypatch):
    real = tables.answered

    def withheld(run, held, source, calls, recipe=None):
        answers = real(run, held, source, calls, recipe)
        return [
            {"error": WITHHELD} if c.op == "screening" else a
            for c, a in zip(calls, answers, strict=True)
        ]

    monkeypatch.setattr(tables, "answered", withheld)
    _, ws = _prepared(tmp_path, _table())
    assert not [f for f in findings_of(ws) if f["id"].startswith(screen.PREFIX)]


def _scale(low: float, at_low: int, at_high: int) -> pd.DataFrame:
    """A scale from ``low`` to 10: of 1000 rows ``at_low`` sit at ``low`` and ``at_high`` at 10."""
    rng = np.random.default_rng(3)
    middle = rng.integers(low + 1, 10, 1000 - at_low - at_high).astype(float)
    values = np.concatenate([np.full(at_low, float(low)), np.full(at_high, 10.0), middle])
    return pd.DataFrame({"score": rng.permutation(values), "other": rng.normal(size=1000)})


def _screening_skipped(reason: str) -> dict:
    return {"check_id": "screening", "columns": [], "reason": reason}


def _card_gaps(ws) -> list[str]:
    return list(ws.get("data_card")["gaps"])


@pytest.mark.parametrize("error", [WITHHELD, UNKNOWN_COLUMN])
def test_a_screening_that_could_not_run_is_published_as_one_skipped_screening(tmp_path, error):
    _, ws = prepared(tmp_path)
    drift = {
        "check_id": "drift",
        "category": "plausibility",
        "severity": "major",
        "columns": ["a"],
        "counts": {"n_rows": 100},
        "statistic": {"name": "ks_d", "value": 0.3, "p_value": 0.0},
    }
    screen.record(ws, {"screening": {"findings": [drift], "not_applicable": []}})
    assert [f for f in findings_of(ws) if f["id"].startswith(screen.PREFIX)]
    screen.record(ws, {"error": error})
    assert ws.get(screen.SKIPPED_CHECKS) == [_screening_skipped(error)]
    assert not [f for f in findings_of(ws) if f["id"].startswith(screen.PREFIX)]


def _runner_answering_screening_with(ctx, result: JobResult) -> None:
    """The runner of ``ctx`` fails the jobs that ask for a screening and answers the others."""
    real = ctx.jobs

    def jobs(request):
        if request.kind == "table" and any(c.op == "screening" for c in request.table.calls):
            return result
        return real(request)

    ctx.jobs = jobs


def _local(folder):
    primary = _table().to_csv(index=False).encode()
    return prepared(folder, validation=False, primary=primary, local=True)


def _reads_outcome_as_predictor(ws) -> bool:
    return any(c[0] == "z" and "y" in c for c in _missing_models(ws))


def test_a_runner_the_firewall_stopped_leaves_no_finding_that_read_the_outcome(tmp_path):
    ctx, ws = _local(tmp_path)
    assert _reads_outcome_as_predictor(ws)  # the prelude did not know the outcome yet
    _with_question(ws)
    stopped = JobResult(
        status="failed_technical", error="FirewallError in firewall", runner_version="0-test"
    )
    _runner_answering_screening_with(ctx, stopped)
    screen.refresh(ctx, ws)  # no StepError: the stage goes on
    assert not [f for f in findings_of(ws) if f["id"].startswith(screen.PREFIX)]
    assert not any(a["id"].startswith("missing:") for a in ws.get("anomalies"))
    (skipped,) = ws.get(screen.SKIPPED_CHECKS)
    assert skipped["check_id"] == "screening" and skipped["columns"] == []
    assert "could not compute" in skipped["reason"]
    assert any(g.startswith("The screening could not run") for g in _card_gaps(ws))


MEASUREMENT_ANOMALIES = {"near_copy", "scale_shift", "unit_break", "mixed_unit"}


def test_a_small_count_of_changed_text_cells_is_hidden_in_the_anomaly(tmp_path):
    frame = _table().assign(label=["plain"] * 798 + ["curly’s", "odd space"])
    _, ws = _prepared(tmp_path, frame)
    (variant,) = [a for a in ws.get("anomalies") if a["kind"] == "text_variants"]
    assert variant["counts"] == {"n_changed": None}
    (tmp_path / "many").mkdir()
    many = _table().assign(label=["plain"] * 790 + ["curly’s"] * 10)
    _, shown = _prepared(tmp_path / "many", many, fresh=True)
    (variant,) = [a for a in shown.get("anomalies") if a["kind"] == "text_variants"]
    assert variant["counts"] == {"n_changed": 10}  # positive control: a count of min_cell shows


def _question_args() -> dict:
    return {
        "question": "Does x relate to y?",
        "requirements": [
            {"label": "exposure", "kind": "exposure", "columns": ["x"], "coverage": "exact"},
            {"label": "outcome", "kind": "outcome", "columns": ["y"], "coverage": "exact"},
        ],
    }


def test_the_screening_of_a_question_reads_the_outcome_among_the_exploration_rows_only(
    tmp_path, monkeypatch
):
    frame = _table()
    _serving(monkeypatch, frame)
    ctx, ws = _prepared(tmp_path, frame)
    _with_question(ws)
    derived.refresh_split_and_findings(ctx, ws)
    stored = ws.get("split")
    call = screen.screening_call(ctx.settings, ["x", "y"], [], [], {}, ["y"], rows=None)
    assert call.args["rows"] is None
    held = screen.exploration_rows(ws)
    assert held is not None
    assert held["fractions"] == stored["fractions"]
    assert held["unit_column"] == stored.get("unit_column")
    assert held["outcomes"] == ["y"] and held["parts"] == ["exploration"]
