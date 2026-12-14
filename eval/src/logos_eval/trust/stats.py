"""Exact binomial rules of the trust bench.

- ``clopper_pearson``: the exact two-sided interval of a count over a count;
  ``upper_one_sided`` and ``lower_one_sided`` are its one-sided bounds.
- ``three_state``: a rate passes when the upper bound is at most 0.10, fails when the lower bound
  is above 0.05, else the evidence is not enough. A look before the planned last one may only fail;
  every look spends alpha / the number of planned looks (Bonferroni).
- ``power_of_rule`` and ``runs_needed``: the chance the rule passes at a true rate, and the fewest
  runs that give it a power of 0.80, both by the exact binomial.
- ``noninferior``: paired runs of two systems on the same datasets, the difference of their pass
  rates with a bootstrap interval that resamples whole datasets (fixed seed), not worse when the
  lower bound is above -0.10; ``noninferiority_runs`` gives the paired runs it needs.
- ``pass_hat_k``: the chance that k repeats of a task all pass, averaged over tasks.
- ``icc`` (one-way ANOVA estimate), ``design_effect`` and ``runs_with_clusters``: runs that share
  a dataset count less than independent ones."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np
from scipy.stats import beta, binom, norm

from logos_eval.value_bench.decide import SEED, strength

LEVEL = 0.95
PASS_BOUND = 0.10
FAIL_BOUND = 0.05
POWER = 0.80
MARGIN = 0.10
RESAMPLES = 10_000

PASS = "pass"
FAIL = "fail"
INSUFFICIENT = "insufficient evidence"


def clopper_pearson(k: int, n: int, level: float = LEVEL) -> tuple[float, float]:
    if not 0 <= k <= n:
        raise ValueError(f"{k} of {n} is not a count over a count")
    tail = (1 - level) / 2
    lo = 0.0 if k == 0 else float(beta.ppf(tail, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(1 - tail, k + 1, n - k))
    return lo, hi


def upper_one_sided(k: int, n: int, level: float = LEVEL) -> float:
    return clopper_pearson(k, n, 2 * level - 1)[1]


def lower_one_sided(k: int, n: int, level: float = LEVEL) -> float:
    return clopper_pearson(k, n, 2 * level - 1)[0]


def three_state(k: int, n: int, look: int = 1, looks: int = 1) -> str:
    """The verdict on a failure rate of k in n at look ``look`` of ``looks`` planned."""
    if not 1 <= look <= looks:
        raise ValueError(f"look {look} is not one of the {looks} planned")
    lo, hi = clopper_pearson(k, n, 1 - (1 - LEVEL) / looks)
    if lo > FAIL_BOUND:
        return FAIL
    if look == looks and hi <= PASS_BOUND:
        return PASS
    return INSUFFICIENT


def _uppers(n: int, level: float) -> np.ndarray:
    k = np.arange(n + 1)
    tail = (1 - level) / 2
    with np.errstate(invalid="ignore"):
        upper = beta.ppf(1 - tail, k + 1, np.maximum(n - k, 1))
    return np.where(k == n, 1.0, upper)


def power_of_rule(n: int, rate: float, bound: float = PASS_BOUND, level: float = LEVEL) -> float:
    """The chance that n runs at a true failure rate ``rate`` give an upper bound <= ``bound``."""
    passing = np.flatnonzero(_uppers(n, level) <= bound)
    return float(binom.pmf(passing, n, rate).sum())


def runs_needed(
    rate: float, bound: float = PASS_BOUND, power: float = POWER, level: float = LEVEL
) -> int:
    """The fewest runs whose exact power to pass reaches ``power`` at a true rate ``rate``."""
    if rate >= bound:
        raise ValueError("a true rate at or above the bound never passes")
    n = 1
    while power_of_rule(n, rate, bound, level) < power:
        n += 1
    return n


def noninferiority_runs(
    discordance: float, margin: float = MARGIN, level: float = LEVEL, power: float = POWER
) -> int:
    """Paired runs for a true difference of zero, ``discordance`` the share of pairs that differ."""
    z = norm.ppf(1 - (1 - level) / 2) + norm.ppf(power)
    return math.ceil(z**2 * discordance / margin**2 - 1e-9)


def noninferior(
    a: Sequence[float],
    b: Sequence[float],
    clusters: Sequence[str],
    margin: float = MARGIN,
    resamples: int = RESAMPLES,
    seed: int = SEED,
) -> dict[str, Any]:
    """Is system a not worse than system b by more than ``margin``? Each run is paired by index."""
    diff = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    names = list(dict.fromkeys(clusters))
    if len(diff) != len(clusters) or not names:
        raise ValueError("one cluster per pair, and at least one pair")
    index = np.array([names.index(c) for c in clusters])
    sums = np.bincount(index, weights=diff, minlength=len(names))
    counts = np.bincount(index, minlength=len(names)).astype(float)
    drawn = np.random.default_rng(seed).integers(0, len(names), size=(resamples, len(names)))
    means = sums[drawn].sum(axis=1) / counts[drawn].sum(axis=1)
    lo, hi = (float(x) for x in np.percentile(means, [2.5, 97.5]))
    return {
        "difference": float(diff.mean()),
        "interval_95": [lo, hi],
        "margin": margin,
        "not_worse": lo > -margin,
        "pairs": len(diff),
        "strength": strength({"a_minus_b": sums / counts}, len(names)),
    }


def pass_hat_k(counts: Sequence[tuple[int, int]], k: int) -> float:
    """``counts`` holds (passes, repeats) per task; pass^k is the mean of C(c, k) / C(n, k)."""
    if not counts or any(n < k for _, n in counts):
        raise ValueError(f"every task needs at least {k} repeats")
    return float(np.mean([math.comb(c, k) / math.comb(n, k) for c, n in counts]))


def icc(groups: Sequence[Sequence[float]]) -> float:
    """The intraclass correlation of one-way ANOVA, with unequal group sizes."""
    groups = [np.asarray(g, dtype=float) for g in groups if len(g)]
    sizes = np.array([len(g) for g in groups], dtype=float)
    total, g = sizes.sum(), len(groups)
    if g < 2 or total <= g:
        raise ValueError("two groups and more values than groups are needed")
    grand = np.concatenate(groups).mean()
    between = sum(n * (x.mean() - grand) ** 2 for n, x in zip(sizes, groups, strict=True))
    within = sum(((x - x.mean()) ** 2).sum() for x in groups)
    msb, msw = between / (g - 1), within / (total - g)
    k0 = (total - (sizes**2).sum() / total) / (g - 1)
    denominator = msb + (k0 - 1) * msw
    return float((msb - msw) / denominator) if denominator else 0.0


def design_effect(intraclass: float, mean_cluster_size: float) -> float:
    return 1 + (mean_cluster_size - 1) * intraclass


def runs_with_clusters(runs: int, intraclass: float, mean_cluster_size: float) -> int:
    """Runs to plan when ``runs`` independent ones would do and runs share their dataset."""
    return math.ceil(runs * design_effect(intraclass, mean_cluster_size) - 1e-9)
