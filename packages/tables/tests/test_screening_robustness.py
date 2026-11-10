"""A check that breaks loses only its own result, an overfitted model concludes nothing, and the
rows missing in one column of a pair cannot be read off the numbers of the pair."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from logos_tables.firewall import screened_call
from logos_tables.screening import registry
from logos_tables.screening.model import Check, Hit
from tests.screening_args import build


def _broken(table):
    raise ValueError("cell text that must not leave")


def _not_finite(table):
    good = {"name": "icc", "value": 0.5}
    bad = {"name": "icc", "value": float("nan")}
    return [Hit(["a"], {"n_rows": 50}, good), Hit(["b"], {"n_rows": 50}, bad)]


def _table() -> pd.DataFrame:
    values = np.arange(100, dtype=float)
    return pd.DataFrame({"a": values, "b": values % 7, "c": np.where(values < 50, np.nan, 1.0)})


def _with(monkeypatch, *checks: Check) -> None:
    monkeypatch.setattr(registry, "CHECKS", (*checks, *registry.CHECKS))


def _broken_check(run) -> Check:
    return Check("drift", "plausibility", "major", run)


def test_a_check_that_raises_is_a_reason_and_the_other_checks_keep_their_results(monkeypatch):
    frame = _table()
    alone = screened_call(frame, "screening", build(numeric=["a", "b", "c"]))["screening"]
    assert alone["findings"], "the control must find something for the comparison to mean anything"
    _with(monkeypatch, _broken_check(_broken))
    seen = screened_call(frame, "screening", build(numeric=["a", "b", "c"]))["screening"]
    assert seen["findings"] == alone["findings"]
    assert {"check_id": "drift", "columns": [], "reason": "check_failed"} in seen["not_applicable"]
    assert "cell text" not in str(seen)


def test_a_number_that_is_not_finite_loses_only_its_own_finding(monkeypatch):
    _with(monkeypatch, _broken_check(_not_finite))
    seen = screened_call(_table(), "screening", build(numeric=["a", "b", "c"]))["screening"]
    assert {"check_id": "drift", "columns": ["b"], "reason": "not_finite"} in seen["not_applicable"]
    ours = [f for f in seen["findings"] if f["check_id"] == "drift" and f["columns"] == ["a"]]
    assert ours and ours[0]["statistic"]["value"] == 0.5


def test_a_failed_reading_of_the_shapes_leaves_the_other_checks(monkeypatch):
    def broken_shapes(table):
        raise ValueError("no")

    monkeypatch.setattr(registry.distribution, "shapes", broken_shapes)
    seen = screened_call(_table(), "screening", build(numeric=["a", "b", "c"]))["screening"]
    assert {"check_id": "shapes", "columns": [], "reason": "check_failed"} in seen["not_applicable"]
    assert seen["shapes"] == []
    assert "value_completeness" in {f["check_id"] for f in seen["findings"]}


def _inflated() -> pd.DataFrame:
    """A count with far more zeros than its values above zero give."""
    rng = np.random.default_rng(6)
    counts = rng.poisson(4.0, size=600).astype(float)
    counts[:300] = 0.0
    return pd.DataFrame({"visits": rng.permutation(counts), "x": rng.normal(size=600)})


def _zero_inflation(frame: pd.DataFrame) -> tuple[list[dict], list[dict]]:
    seen = screened_call(frame, "screening", build(numeric=["visits", "x"]))["screening"]
    found = [f for f in seen["findings"] if f["check_id"] == "zero_inflation"]
    return found, [s for s in seen["not_applicable"] if s["check_id"] == "zero_inflation"]


def test_a_failed_reading_of_the_shapes_says_zero_inflation_did_not_run(monkeypatch):
    found, skipped = _zero_inflation(_inflated())
    assert [f["columns"] for f in found] == [["visits"]] and skipped == []  # the positive control

    def broken_shapes(table):
        raise ValueError("no")

    monkeypatch.setattr(registry.distribution, "shapes", broken_shapes)
    found, skipped = _zero_inflation(_inflated())
    assert found == []
    assert skipped == [{"check_id": "zero_inflation", "columns": [], "reason": "check_failed"}]


def test_a_check_that_needs_no_shape_is_not_skipped_when_the_shapes_fail(monkeypatch):
    monkeypatch.setattr(registry.distribution, "shapes", lambda table: 1 / 0)
    seen = screened_call(_inflated(), "screening", build(numeric=["visits", "x"]))["screening"]
    broke = {s["check_id"] for s in seen["not_applicable"] if s["reason"] == "check_failed"}
    assert broke == {"shapes", "zero_inflation"}  # no other check read a shape it needs


def _overfit(rows: int) -> pd.DataFrame:
    """An exposure unrelated to six covariates: with few rows the model still separates it."""
    rng = np.random.default_rng(3)
    data = {f"x{i}": rng.normal(size=rows) for i in range(6)}
    data["dose"] = rng.integers(0, 2, size=rows).astype(float)
    return pd.DataFrame(data)


def _positivity(frame: pd.DataFrame, floor: float) -> dict:
    names = [f"x{i}" for i in range(6)]
    args = build(
        numeric=[*names, "dose"],
        positivity=[{"exposure": "dose", "covariates": names}],
        positivity_min_rows_per_parameter=floor,
    )
    return screened_call(frame, "screening", args)["screening"]


def test_too_few_rows_per_parameter_is_a_reason_and_not_a_finding():
    frame = _overfit(20)
    found = [f for f in _positivity(frame, 0.1)["findings"] if f["check_id"] == "positivity"]
    assert found, "without the floor this table must give the finding that the floor removes"
    seen = _positivity(frame, 10.0)
    assert [f for f in seen["findings"] if f["check_id"] == "positivity"] == []
    assert {
        "check_id": "positivity",
        "columns": ["dose", *[f"x{i}" for i in range(6)]],
        "reason": "too_few_rows",
    } in seen["not_applicable"]


def test_enough_rows_per_parameter_still_reaches_a_conclusion():
    rows = 400
    rng = np.random.default_rng(5)
    x = rng.normal(size=rows)
    frame = pd.DataFrame({"x": x, "dose": (x > 0).astype(float)})
    args = build(
        numeric=["x", "dose"],
        positivity=[{"exposure": "dose", "covariates": ["x"]}],
        positivity_min_rows_per_parameter=10.0,
    )
    seen = screened_call(frame, "screening", args)["screening"]
    assert "positivity" in {f["check_id"] for f in seen["findings"]}


def _pair(alone: int) -> pd.DataFrame:
    both = 40
    first = np.array([np.nan] * (both + alone) + [1.0] * (160 - alone))
    second = np.array([np.nan] * both + [1.0] * 160)
    return pd.DataFrame({"p": first, "q": second, "r": np.arange(200, dtype=float)})


def _co_missing(frame: pd.DataFrame) -> dict:
    args = build(numeric=["p", "q", "r"], co_missing_jaccard=0.5)
    seen = screened_call(frame, "screening", args)["screening"]["findings"]
    return next(f for f in seen if f["check_id"] == "co_missing")


def test_a_small_difference_of_the_pair_shows_the_real_overlap_and_the_real_count():
    frame = _pair(3)
    hit = _co_missing(frame)
    assert hit["counts"] == {"n_both": 40, "n_either": 43}
    assert hit["statistic"]["value"] == pytest.approx(40 / 43, abs=1e-6)  # not 40 / 45
    # the count is the rows missing in either column: what the missing count of each column, which
    # the data card publishes, and the rows missing in both already give
    missing = int(frame["p"].isna().sum() + frame["q"].isna().sum())
    assert hit["counts"]["n_either"] == missing - hit["counts"]["n_both"]


def test_a_difference_of_zero_or_from_the_floor_shows_the_real_numbers():
    assert _co_missing(_pair(0))["counts"] == {"n_both": 40, "n_either": 40}
    hit = _co_missing(_pair(5))
    assert hit["counts"] == {"n_both": 40, "n_either": 45}
    assert hit["statistic"]["value"] == pytest.approx(40 / 45, abs=1e-6)
