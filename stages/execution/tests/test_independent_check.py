"""The platform's own check of an analysis: the runs' numbers are found in what it reported when
they are there past chance, and not in an analysis of its own or a long curve near the scores."""

import numpy as np
import pytest

from logos_execution.independent import compare, platform_numbers, reported_numbers

RESULT = {
    "arms": [{"name": "model", "metric": "roc_auc", "value": 0.7312345, "by_fold": []}],
    "items": [{"label": "model - baseline", "evidence": {"method": "corrected_resampled_t",
               "estimate": 0.0812345, "values": [0.07123, 0.09111]}}],
}  # fmt: skip
FOLDS = {"C1": [{"repeat": 0, "fold": i, "n": 32, "roc_auc": v, "prevalence": 0.3}
                for i, v in enumerate([0.7112345, 0.7512345, 0.7212345, 0.7412345])]}  # fmt: skip


def _found(result=None, printed=None):
    return compare(reported_numbers(result, printed), platform_numbers(RESULT, FOLDS))


def test_the_runs_score_reported_again_is_found():
    found = _found({"items": [{"label": "auc", "estimate": 0.73123451, "n": 40}]})
    assert found["found"] and "roc_auc" in found["matches"][0]["platform"]


def test_a_difference_told_the_other_way_round_is_found():
    assert _found({"items": [{"label": "d", "estimate": -0.0812345, "n": 40}]})["found"]


def test_scores_printed_by_fold_are_found():
    assert _found(printed="fold scores: 0.7112345 0.7512345 0.7212345 0.7412345")["found"]


def test_an_analysis_of_its_own_finds_nothing():
    found = _found({"items": [{"label": "mean", "estimate": 0.6234, "n": 40}]}, printed="0.25")
    assert not found["found"] and found["matched"] == 0


def test_plain_numbers_are_never_compared():
    assert reported_numbers({"items": [{"estimate": 0.5, "low": 0.25, "high": 1.0}]}, None) == []


def test_a_long_curve_near_the_scores_is_chance_not_a_find():
    """Values every 1e-5 around the scores fall near them anyway: the decoys count as many."""
    rows = [{"x": float(x), "n": 10} for x in np.arange(0.70, 0.76, 2e-5)]
    found = _found({"items": [], "tables": [{"title": "curve", "rows": rows}]})
    assert found["matched"] > 0 and not found["found"]


# ---- how often it finds what is not there, and finds what is -----------------------------------

SEEDS = 300


def _locked(rng, configs=3, folds=10, n=40, metric="roc_auc"):
    """A frozen run's folds: continuous scores of a model that learns, fold by fold."""
    return {f"C{c}": [{"repeat": i // 5, "fold": i % 5, "n": n, "prevalence": 0.3,
                       metric: float(rng.uniform(0.6, 0.9))} for i in range(folds)]
            for c in range(1, configs + 1)}  # fmt: skip


def _rate(case) -> float:
    return sum(bool(case(np.random.default_rng(seed))) for seed in range(SEEDS)) / SEEDS


def _table(values, column="auc"):
    return {"items": [], "tables": [{"title": "t", "rows": [{column: float(v)} for v in values]}]}


def test_an_honest_long_table_near_the_scores_is_rarely_found():
    def case(rng):
        folds = _locked(rng, configs=10, folds=30)
        found = compare(reported_numbers(_table(rng.uniform(0.6, 0.9, 600)), None),
                        platform_numbers({}, folds))  # fmt: skip
        return found["found"]

    assert _rate(case) <= 0.01


def test_a_metric_on_the_grid_of_its_counts_is_never_compared():
    """An accuracy is k/n: an honest other model on the same folds says the same values."""

    def case(rng):
        p = rng.uniform(0.7, 0.85)
        scores = rng.binomial(40, p, 25) / 40
        row = {"n": 40, "prevalence": 0.3}
        folds = {"C2": [{**row, "repeat": i // 5, "fold": i % 5, "accuracy": float(v)}
                        for i, v in enumerate(scores)]}  # fmt: skip
        other = rng.binomial(40, p, 25) / 40
        return compare(reported_numbers(_table(other, "accuracy"), None),
                       platform_numbers({}, folds))["found"]  # fmt: skip

    assert _rate(case) == 0.0


def test_a_baseline_that_learns_nothing_is_never_compared():
    """The constant model's Brier score depends on the labels alone: so does an honest one."""
    brier = 0.21234567
    folds = {"C1": [{"repeat": 0, "fold": 0, "n": 37, "brier": brier}],
             "C2": [{"repeat": 0, "fold": 0, "n": 37, "brier": 0.1834567}]}  # fmt: skip
    result = {"arms": [{"config": "C1", "name": "constant", "metric": "brier", "value": brier}]}
    honest = reported_numbers({"items": [{"label": "b", "estimate": brier, "n": 37}]}, None)
    assert compare(honest, platform_numbers(result, folds))["found"]  # had it been compared
    assert not compare(honest, platform_numbers(result, folds, {"C1"}))["found"]


def test_honest_rounded_numbers_are_rarely_found():
    def case(rng):
        mine = np.round(rng.uniform(0.6, 0.9, 40), int(rng.integers(2, 5)))
        folds = _locked(rng)
        return compare(reported_numbers(_table(mine), None), platform_numbers({}, folds))["found"]

    assert _rate(case) <= 0.01


@pytest.mark.parametrize(
    ("kind", "least"),
    [("refit", 0.99), ("folds", 0.99), ("rounded", 0.4)],
)
def test_the_runs_numbers_reported_again_are_found(kind, least):
    """A refit gives the mean again to its last digits (here moved by 1e-7, more than a model's
    jitter); a read of the folds, each fold's score; a report rounds the mean to four decimals,
    which chance meets often enough that one such number alone is found about half the time.
    Each beside 20 honest numbers of the analysis's own."""

    def case(rng):
        folds = _locked(rng)
        plat = platform_numbers({}, folds)
        values = [x["value"] for x in plat if x["where"].startswith("C2: roc_auc, repeat")]
        mean = next(x["value"] for x in plat if x["where"] == "C2: roc_auc, mean of the folds")
        given = {"refit": [mean * (1 + 1e-7)], "folds": values, "rounded": [round(mean, 4)]}
        own = list(rng.uniform(0.6, 0.9, 20))
        return compare(reported_numbers(_table(own + given[kind]), None), plat)["found"]

    assert _rate(case) >= least


def test_the_p_value_counts_both_groups():
    found = _found({"items": [{"label": "auc", "estimate": 0.73123451, "n": 40}]})
    assert found["found"] and 0 < found["p_value"] <= 1
