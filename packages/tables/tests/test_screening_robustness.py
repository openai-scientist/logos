"""A check that breaks loses only its own result, an overfitted model concludes nothing, and the
rows missing in one column of a pair cannot be read off the numbers of the pair."""

from __future__ import annotations

import numpy as np
import pandas as pd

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
