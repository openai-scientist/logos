"""Estimators of the means families: group differences, k-group tests and correlations.

Two-level exposures follow one sign rule: the estimate is the level other than the row's
``reference_level`` minus the reference level. A numeric exposure is read per one unit."""

from __future__ import annotations

import itertools
import math

import numpy as np
from logos_contract.artifacts import AnalysisFamily
from logos_contract.jobs import Estimate
from scipy import optimize, stats

from logos_analysis.registry.core import CI_LEVEL, Analysis, NotComputedError, family
from logos_analysis.registry.regression import (
    cluster_diagnostics,
    cluster_groups,
    clustered_difference,
)

BOOTSTRAP_RESAMPLES = 2000


def _equivalence_level(analysis: Analysis) -> float:
    return 1 - 2 * analysis.row.alpha


def _label(value: object) -> str:
    return f"{value:g}" if isinstance(value, float) else str(value)


def _column(analysis: Analysis, names: list[str]) -> str:
    if not names or names[0] not in analysis.frame.columns:
        raise NotComputedError("missing_variable")
    return names[0]


def _numbers(analysis: Analysis, name: str) -> np.ndarray:
    """A column as numbers: a categorical column is read as its position in the card order."""
    column = analysis.frame[name]
    if column.dtype.kind in "fiub":
        return column.to_numpy(dtype=float)
    order = analysis.levels.get(name)
    if not order:
        raise NotComputedError("levels")
    positions = {level: i for i, level in enumerate(order)}
    try:
        return np.array([positions[_label(v)] for v in column], dtype=float)
    except KeyError:
        raise NotComputedError("levels") from None


def _labels(analysis: Analysis, name: str) -> np.ndarray:
    return np.array([_label(v) for v in analysis.frame[name]])


def _two_groups(analysis: Analysis) -> tuple[np.ndarray, np.ndarray]:
    """The outcome of the other level and of the reference level."""
    outcome = _numbers(analysis, _column(analysis, analysis.row.outcome))
    labels = _labels(analysis, _column(analysis, analysis.row.exposure))
    reference = analysis.row.reference_level
    observed = set(labels)
    if reference is None or len(observed) != 2 or reference not in observed:
        raise NotComputedError("levels")
    (other,) = observed - {reference}
    return outcome[labels == other], outcome[labels == reference]


def _k_groups(analysis: Analysis) -> list[np.ndarray]:
    outcome = _numbers(analysis, _column(analysis, analysis.row.outcome))
    labels = _labels(analysis, _column(analysis, analysis.row.exposure))
    observed = sorted(set(labels))
    if len(observed) < 3:
        raise NotComputedError("levels")
    return [outcome[labels == level] for level in observed]


def _estimate(
    value: float,
    ci: tuple[float, float],
    ci90: tuple[float, float],
    p_value: float,
    n_used: int,
    residual_df: int | None = None,
    min_cell: int | None = None,
    se: float | None = None,
    df: float | None = None,
) -> Estimate:
    numbers = (value, *ci, *ci90, p_value)
    if not all(math.isfinite(x) for x in numbers):
        raise NotComputedError("error")
    return Estimate(
        metric="",
        value=value,
        ci_low=ci[0],
        ci_high=ci[1],
        ci90_low=ci90[0],
        ci90_high=ci90[1],
        p_value=p_value,
        n_used=n_used,
        residual_df=residual_df,
        min_cell=min_cell,
        se=se if se is not None and se > 0 else None,
        df=df,
    )


def _named(estimate: Estimate, metric: str) -> Estimate:
    return estimate.model_copy(update={"metric": metric})


@family(AnalysisFamily.mean_difference, p_kind="symmetric", diagnose=cluster_diagnostics)
def mean_difference(analysis: Analysis) -> Estimate:
    """The Welch difference of the group means; on rows that repeat a unit, the same difference
    with standard errors clustered by unit."""
    groups = cluster_groups(analysis)
    if groups is not None:
        outcome = _numbers(analysis, _column(analysis, analysis.row.outcome))
        labels = _labels(analysis, _column(analysis, analysis.row.exposure))
        reference = analysis.row.reference_level
        if reference is None or len(set(labels)) != 2 or reference not in set(labels):
            raise NotComputedError("levels")
        return clustered_difference(analysis, outcome, labels != reference, groups)
    other, reference = _two_groups(analysis)
    if len(other) < 2 or len(reference) < 2:
        raise NotComputedError("too_few_rows")
    sizes = (len(other), len(reference))
    variances = (other.var(ddof=1) / sizes[0], reference.var(ddof=1) / sizes[1])
    se = math.sqrt(sum(variances))
    if se == 0:
        raise NotComputedError("error")
    df = sum(variances) ** 2 / sum(v**2 / (m - 1) for v, m in zip(variances, sizes, strict=True))
    diff = float(other.mean() - reference.mean())

    def interval(level: float) -> tuple[float, float]:
        half = stats.t.ppf(1 - (1 - level) / 2, df) * se
        return diff - half, diff + half

    p_value = 2 * stats.t.sf(abs(diff / se), df)
    return _named(
        _estimate(
            diff,
            interval(CI_LEVEL),
            interval(_equivalence_level(analysis)),
            float(p_value),
            len(other) + len(reference),
            min_cell=min(sizes),
            se=se,
            df=float(df),
        ),
        "mean_difference",
    )


@family(AnalysisFamily.rank_difference, p_kind="exact")
def rank_difference(analysis: Analysis) -> Estimate:
    other, reference = _two_groups(analysis)
    n1, n2 = len(other), len(reference)
    if n1 < 1 or n2 < 1:
        raise NotComputedError("too_few_rows")
    ranks = stats.rankdata(np.concatenate([other, reference]))
    a12 = (ranks[:n1].sum() - n1 * (n1 + 1) / 2) / (n1 * n2)
    value = float(a12 - 0.5)
    # When every pair falls one way the Hanley-McNeil variance is 0 and the interval would have
    # no width; the variance is then taken half a pair inside, so few rows give a wide interval.
    edge = 0.5 / (n1 * n2)
    a12 = min(max(a12, edge), 1 - edge)
    q1 = a12 / (2 - a12)
    q2 = 2 * a12**2 / (1 + a12)
    variance = (a12 * (1 - a12) + (n1 - 1) * (q1 - a12**2) + (n2 - 1) * (q2 - a12**2)) / (n1 * n2)
    se = math.sqrt(max(variance, 0.0))

    def interval(level: float) -> tuple[float, float]:
        half = stats.norm.ppf(1 - (1 - level) / 2) * se
        return max(-0.5, value - half), min(0.5, value + half)

    try:
        p_value = float(stats.mannwhitneyu(other, reference, alternative="two-sided").pvalue)
    except ValueError:
        raise NotComputedError("error") from None
    return _named(
        _estimate(
            value,
            interval(CI_LEVEL),
            interval(_equivalence_level(analysis)),
            p_value,
            n1 + n2,
            min_cell=min(n1, n2),
            se=se,
        ),
        "a12_minus_half",
    )


def _eta_squared_interval(f_value: float, df1: int, df2: int, total: int, level: float):
    """Eta squared limits from the noncentral F distribution (the Steiger inversion)."""
    tail = (1 - level) / 2

    def limit(q: float) -> float:
        if stats.ncf.cdf(f_value, df1, df2, 0.0) < q:
            return 0.0
        high = 10.0
        while stats.ncf.cdf(f_value, df1, df2, high) > q and high < 1e7:
            high *= 2

        def gap(ncp: float) -> float:
            return float(stats.ncf.cdf(f_value, df1, df2, ncp)) - q

        return float(optimize.brentq(gap, 0.0, high, xtol=1e-12))

    lower, upper = limit(1 - tail), limit(tail)
    return lower / (lower + total), upper / (upper + total)


@family(AnalysisFamily.anova, p_kind="omnibus")
def anova(analysis: Analysis) -> Estimate:
    groups = _k_groups(analysis)
    total = sum(len(g) for g in groups)
    df1, df2 = len(groups) - 1, total - len(groups)
    if df2 < 1:
        raise NotComputedError("too_few_rows")
    everything = np.concatenate(groups)
    grand = everything.mean()
    between = sum(len(g) * (g.mean() - grand) ** 2 for g in groups)
    within = sum(((g - g.mean()) ** 2).sum() for g in groups)
    if within == 0:
        raise NotComputedError("error")
    f_value = (between / df1) / (within / df2)
    p_value = float(stats.f.sf(f_value, df1, df2))
    return _named(
        _estimate(
            float(between / (between + within)),
            _eta_squared_interval(f_value, df1, df2, total, CI_LEVEL),
            _eta_squared_interval(f_value, df1, df2, total, _equivalence_level(analysis)),
            p_value,
            total,
            residual_df=df2,
            min_cell=min(len(g) for g in groups),
        ),
        "eta_squared",
    )


#: Resamples whose epsilon squared is computed together; bounds the memory of one block.
RESAMPLE_BLOCK = 250


def _epsilon_squared(position: np.ndarray, codes: np.ndarray, distinct: int) -> np.ndarray:
    """Epsilon squared of a block of bootstrap resamples (one per row of ``position`` and
    ``codes``): the Kruskal-Wallis H with its tie correction divided by n - 1, as
    ``stats.kruskal`` computes it. ``position`` holds each resampled row's index among the sorted
    distinct outcome values, so the average ranks come from counts and no resample is sorted. NaN
    for a resample with fewer than two groups or a single value."""
    block, n = position.shape
    groups = int(codes.max()) + 1
    row = np.arange(block)[:, None]
    counts = np.bincount((row * distinct + position).ravel(), minlength=block * distinct)
    counts = counts.reshape(block, distinct)
    ranks = np.cumsum(counts, axis=1) - (counts - 1) / 2.0
    at = np.take_along_axis(ranks, position, axis=1)
    cells = (row * groups + codes).ravel()
    sizes = np.bincount(cells, minlength=block * groups).reshape(block, groups)
    sums = np.bincount(cells, weights=at.ravel(), minlength=block * groups).reshape(block, groups)
    ties = 1.0 - np.sum(counts.astype(float) ** 3 - counts, axis=1) / (n**3 - n)
    present = sizes > 0
    spread = np.sum(np.where(present, sums**2 / np.maximum(sizes, 1), 0.0), axis=1)
    usable = (present.sum(axis=1) >= 2) & (ties != 0)
    h = (12.0 / (n * (n + 1)) * spread - 3 * (n + 1)) / np.where(usable, ties, 1.0)
    return np.where(usable, h / (n - 1), np.nan)


@family(AnalysisFamily.kruskal, p_kind="omnibus")
def kruskal(analysis: Analysis) -> Estimate:
    outcome = _numbers(analysis, _column(analysis, analysis.row.outcome))
    labels = _labels(analysis, _column(analysis, analysis.row.exposure))
    groups = _k_groups(analysis)
    total = len(outcome)
    try:
        test = stats.kruskal(*groups)
    except ValueError:
        raise NotComputedError("error") from None
    epsilon = float(test.statistic) / (total - 1)

    codes = np.unique(labels, return_inverse=True)[1]
    distinct, position = np.unique(outcome, return_inverse=True)
    rng = np.random.default_rng(analysis.seed)
    blocks = []
    for first in range(0, BOOTSTRAP_RESAMPLES, RESAMPLE_BLOCK):
        block = min(RESAMPLE_BLOCK, BOOTSTRAP_RESAMPLES - first)
        picked = np.stack([rng.integers(0, total, total) for _ in range(block)])
        blocks.append(_epsilon_squared(position[picked], codes[picked], len(distinct)))
    every = np.concatenate(blocks)
    draws = every[~np.isnan(every)].tolist()
    if not draws:
        raise NotComputedError("error")

    def interval(level: float) -> tuple[float, float]:
        tail = 100 * (1 - level) / 2
        low, high = np.percentile(draws, [tail, 100 - tail])
        return float(low), float(high)

    return _named(
        _estimate(
            epsilon,
            interval(CI_LEVEL),
            interval(_equivalence_level(analysis)),
            float(test.pvalue),
            total,
            residual_df=total - len(groups),
            min_cell=min(len(g) for g in groups),
        ),
        "epsilon_squared",
    )


#: Up to this many rows without ties, the p of Spearman's rho counts every order of the ranks,
#: as R's ``cor.test`` does; the t approximation is far off on so few rows.
_EXACT_SPEARMAN_ROWS = 9


def _exact_spearman_p(x: np.ndarray, y: np.ndarray, r: float) -> float | None:
    """The two-sided exact p of Spearman's rho ``r``: twice the share of the orders of the ranks
    whose rho is at least as far on the side of ``r``, at most 1. None with ties or too many
    rows."""
    n = len(x)
    if n > _EXACT_SPEARMAN_ROWS or len(set(x)) < n or len(set(y)) < n:
        return None
    ranks = np.array(list(itertools.permutations(range(n))), dtype=float)
    rhos = 1 - 6 * ((ranks - np.arange(n)) ** 2).sum(axis=1) / (n * (n**2 - 1))
    gap = 1e-9  # rho takes few values; compare up to the rounding of the sum
    side = (rhos >= r - gap).mean() if r >= 0 else (rhos <= r + gap).mean()
    return float(min(1.0, 2 * side))


def _correlation(analysis: Analysis, method: str) -> Estimate:
    x = _numbers(analysis, _column(analysis, analysis.row.exposure))
    y = _numbers(analysis, _column(analysis, analysis.row.outcome))
    n = len(x)
    if n < 4:
        raise NotComputedError("too_few_rows")
    if np.ptp(x) == 0 or np.ptp(y) == 0:
        raise NotComputedError("error")
    if method == "pearson_r":
        r = float(stats.pearsonr(x, y).statistic)
    else:
        r = float(stats.spearmanr(x, y).statistic)
    if abs(r) >= 1:
        p_value, ci, ci90 = 0.0, (r, r), (r, r)
    else:
        t_value = r * math.sqrt((n - 2) / (1 - r**2))
        p_value = float(2 * stats.t.sf(abs(t_value), n - 2))

        def interval(level: float) -> tuple[float, float]:
            half = stats.norm.ppf(1 - (1 - level) / 2) / math.sqrt(n - 3)
            return math.tanh(math.atanh(r) - half), math.tanh(math.atanh(r) + half)

        ci, ci90 = interval(CI_LEVEL), interval(_equivalence_level(analysis))
    exact = None if method == "pearson_r" else _exact_spearman_p(x, y, r)
    p_value = p_value if exact is None else exact
    return _named(_estimate(r, ci, ci90, p_value, n, residual_df=n - 2), method)


@family(AnalysisFamily.pearson, p_kind="symmetric")
def pearson(analysis: Analysis) -> Estimate:
    return _correlation(analysis, "pearson_r")


@family(AnalysisFamily.spearman, p_kind="symmetric")
def spearman(analysis: Analysis) -> Estimate:
    return _correlation(analysis, "spearman_rho")
