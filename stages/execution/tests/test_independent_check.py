"""The platform's own check of an analysis: the runs' numbers are found in what it reported when
they are there past chance, and not in an analysis of its own or a long curve near the scores."""

import numpy as np
import pytest

from logos_execution.independent import compare, platform_numbers, reported_numbers

# ---- how often it finds what is not there, and finds what is -----------------------------------

SEEDS = 100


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

    assert _rate(case) == 0


def test_honest_rounded_numbers_are_rarely_found():
    def case(rng):
        mine = np.round(rng.uniform(0.6, 0.9, 40), int(rng.integers(2, 5)))
        folds = _locked(rng)
        return compare(reported_numbers(_table(mine), None), platform_numbers({}, folds))["found"]

    assert _rate(case) == 0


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
