"""The calibration finds a fault when there is one, and reads the platform's own conclusions. The
cells used here need no public table."""

from __future__ import annotations

import numpy as np
import pytest

from logos_eval import calibrate


@pytest.mark.parametrize(
    ("conclusion", "true", "wrong"),
    [
        ("better_meaningful", 0.02, True), ("better_meaningful", 0.021, False),
        ("equivalent", 0.02, True), ("equivalent", -0.02, True), ("equivalent", 0.01, False),
        ("better_size_unclear", 0.0, True), ("better_size_unclear", 0.001, False),
        ("worse", 0.0, True), ("worse", -0.001, False), ("inconclusive", 0.0, False),
    ],
)  # fmt: skip
def test_a_conclusion_is_false_up_to_the_boundary_its_test_guards(conclusion, true, wrong):
    assert calibrate.false(conclusion, true, 0.02) == wrong


def test_a_study_is_locked_run_and_read_by_the_platform():
    (found,) = calibrate.study("skewed-few-none", 0)
    assert found["level"] == "confirmation" and found["true"] == 0
    assert found["low"] < found["estimate"] < found["high"]
    assert found["conclusion"] == found["again"]


def test_the_levels_of_a_subgroup_are_read_with_their_test_and_too_many_found_is_a_finding():
    cell = calibrate.CELLS["subgroup-rows"]
    (found,) = calibrate.study(cell.name, 0)
    assert 0 <= found["levels_differ_p"] <= 1
    said = [0.01] * 90 + [0.5] * 910
    rows = [{**r, "levels_differ_p": p} for r, p in zip(_rows(["x"] * 1000), said, strict=True)]
    line = calibrate.summary(cell, rows, 1000)
    assert line["comparisons"]["H1/sealed/E1"]["levels_said_to_differ"]["count"] == 90
    assert any("said to differ in 90 of 1000" in f for f in line["findings"])


def _rows(conclusions, low=-0.5, high=0.5):
    return [
        {"seed": i, "key": "H1/sealed/E1", "level": "confirmation", "estimate": 0.0, "low": low,
         "high": high, "true": 0.0, "conclusion": c, "adjusted_by": "none", "answer": "x",
         "again": c}
        for i, c in enumerate(conclusions)
    ]  # fmt: skip


def test_too_many_false_conclusions_are_a_finding_and_the_promised_rate_is_not():
    cell = calibrate.CELLS["skewed-few-none"]
    fine = calibrate.summary(cell, _rows(["worse"] * 25 + ["inconclusive"] * 975), 1000)
    assert fine["findings"] == [] and fine["as_expected"]
    bad = calibrate.summary(cell, _rows(["worse"] * 80 + ["inconclusive"] * 920), 1000)
    assert len(bad["findings"]) == 2 and not bad["as_expected"]


def test_a_study_that_broke_stays_in_the_line():
    cell = calibrate.CELLS["skewed-few-none"]
    rows = [*_rows(["inconclusive"] * 9), {"seed": 9, "error": "MemoryError: "}]
    line = calibrate.summary(cell, rows, 10)
    assert line["studies"] == 10 and line["broken_studies"] == 1 and not line["as_expected"]


@pytest.mark.parametrize("metric", ["roc_auc", "average_precision"])
def test_the_truth_of_a_fitted_model_is_what_it_scores_in_the_population(metric):
    from sklearn import metrics

    rng = np.random.default_rng(3)
    expected = rng.uniform(0.02, 0.6, 400_000)
    score = np.round(expected + rng.normal(0, 0.1, len(expected)), 2)  # with ties
    drawn = rng.random(len(expected)) < expected
    read = {"roc_auc": metrics.roc_auc_score, "average_precision": metrics.average_precision_score}
    exact = calibrate.population(metric, expected, score)
    assert abs(exact - read[metric](drawn, score)) < 0.004


def test_a_model_that_knows_nothing_has_the_truth_of_any_other():
    expected = np.full(1000, 0.1)
    score = np.random.default_rng(1).random(1000)
    assert calibrate.population("roc_auc", expected, score) == pytest.approx(0.5)
    assert calibrate.population("average_precision", expected, score) == pytest.approx(0.1)


def test_outcomes_lost_by_their_value_leave_as_many_in_each_group_but_not_the_same_ones():
    from dataclasses import replace

    base = replace(calibrate.CELLS["skewed-few-none"], rows=20_000, share=0.5, missing=0.3)
    rng = np.random.default_rng(3)
    at_random = calibrate.group_rows(base, rng)
    by_value = calibrate.group_rows(replace(base, missing_by="by_outcome"), rng)
    for made in (at_random, by_value):
        lost = made.groupby("g1")["y"].apply(lambda y: y.isna().mean())
        assert lost.to_numpy() == pytest.approx([0.3, 0.3], abs=0.02)
    first = by_value[by_value["g1"] == "a"]
    whole = calibrate.group_rows(replace(base, missing=0.0), np.random.default_rng(3))
    # the larger outcomes of the first group are lost: what is left is smaller than the whole
    assert first["y"].mean() < whole[whole["g1"] == "a"]["y"].mean() - 0.2


def test_the_quantiles_handed_to_design_are_shaped_as_the_app_shapes_them():
    pytest.importorskip("management")
    from management.workspace.design import aggregates as app

    for n, sd in ((10, 0.95), (400, 12.0), (5, 0.0)):
        rows = np.random.default_rng(n).normal(3, sd, n)
        cut = np.quantile(rows, (np.arange(n) + 0.5) / n)
        assert calibrate.shaped(cut, sd) == app._shaped(cut, sd)
    few = np.quantile(np.random.default_rng(1).normal(size=10), (np.arange(10) + 0.5) / 10)
    assert np.std(calibrate.shaped(few, 0.95), ddof=1) == pytest.approx(0.95, abs=1e-5)
