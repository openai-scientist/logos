"""Estimators of the tables families: chi_square, fisher_exact, two_proportion, mcnemar."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd
from logos_contract.artifacts import AnalysisFamily
from logos_contract.jobs import DiagnosticResult, Estimate
from scipy import stats
from scipy.optimize import brentq
from scipy.stats.contingency import odds_ratio
from statsmodels.stats.proportion import confint_proportions_2indep

from logos_analysis.registry.core import CI_LEVEL, Analysis, NotComputedError, family

_SMALL_EXPECTED = 5.0
_NCP_CEILING = 1e9


def _equivalence_level(analysis: Analysis) -> float:
    """The level of the interval that tests equivalence: 1 - 2 * alpha."""
    return 1 - 2 * analysis.row.alpha


def _column(analysis: Analysis, name: str) -> pd.Series:
    if name not in analysis.frame.columns:
        raise NotComputedError("missing_variable")
    series = analysis.frame[name]
    if pd.api.types.is_numeric_dtype(series) or pd.api.types.is_bool_dtype(series):
        raise NotComputedError("levels")
    return series


def _exposure_and_outcome(analysis: Analysis) -> tuple[str, str]:
    row = analysis.row
    if len(row.exposure) != 1 or len(row.outcome) != 1:
        raise NotComputedError("missing_variable")
    return row.exposure[0], row.outcome[0]


def _require_rows(analysis: Analysis) -> None:
    if analysis.frame.empty:
        raise NotComputedError("too_few_rows")


def _is_event(series: pd.Series, event: str | None, *, paired: bool = False) -> pd.Series:
    """True where the outcome is the event level; the outcome must have two levels.

    A paired variable may show a single level in the data, because only the pair as a whole has
    to carry the event."""
    if event is None:
        raise NotComputedError("levels")
    seen = set(series.unique())
    if len(seen) > 2 or (len(seen) < 2 and not paired) or (len(seen) == 2 and event not in seen):
        raise NotComputedError("levels")
    return series == event


@dataclass(frozen=True)
class _TwoGroups:
    """Event counts of the two exposure groups, the reference group first."""

    ref_events: int
    ref_total: int
    other_events: int
    other_total: int

    @property
    def table(self) -> np.ndarray:
        """Rows: reference, other. Columns: not event, event."""
        return np.array(
            [
                [self.ref_total - self.ref_events, self.ref_events],
                [self.other_total - self.other_events, self.other_events],
            ]
        )


def _two_groups(analysis: Analysis) -> _TwoGroups:
    exposure_name, outcome_name = _exposure_and_outcome(analysis)
    _require_rows(analysis)
    exposure = _column(analysis, exposure_name)
    outcome = _column(analysis, outcome_name)
    levels = sorted(exposure.unique())
    reference = analysis.row.reference_level
    if len(levels) != 2 or reference not in levels:
        raise NotComputedError("levels")
    event = _is_event(outcome, analysis.row.event_level)
    in_reference = exposure == reference
    return _TwoGroups(
        ref_events=int((event & in_reference).sum()),
        ref_total=int(in_reference.sum()),
        other_events=int((event & ~in_reference).sum()),
        other_total=int((~in_reference).sum()),
    )


def _estimate(
    metric: str,
    value: float,
    interval: tuple[float, float],
    equivalence: tuple[float, float],
    p_value: float,
    n_used: int,
    min_cell: int,
) -> Estimate:
    numbers = (value, *interval, *equivalence, p_value)
    if not all(math.isfinite(number) for number in numbers):
        raise NotComputedError("error")
    return Estimate(
        metric=metric,
        value=float(value),
        ci_low=float(interval[0]),
        ci_high=float(interval[1]),
        ci90_low=float(equivalence[0]),
        ci90_high=float(equivalence[1]),
        p_value=float(min(max(p_value, 0.0), 1.0)),
        n_used=n_used,
        min_cell=min_cell,
    )


def _small_expected(value: float) -> DiagnosticResult:
    return DiagnosticResult(
        check="expected_cell_below_5", value=float(value), bad=value < _SMALL_EXPECTED
    )


# chi_square


def _crosstab(analysis: Analysis) -> pd.DataFrame:
    exposure_name, outcome_name = _exposure_and_outcome(analysis)
    _require_rows(analysis)
    table = pd.crosstab(_column(analysis, exposure_name), _column(analysis, outcome_name))
    if table.shape[0] < 2 or table.shape[1] < 2:
        raise NotComputedError("levels")
    return table


def _noncentrality_bounds(statistic: float, df: int, level: float) -> tuple[float, float]:
    """The noncentrality parameters whose distribution puts the statistic at each tail."""
    tail = (1 - level) / 2

    def cdf(noncentrality: float) -> float:
        if noncentrality == 0:
            return float(stats.chi2.cdf(statistic, df))
        return float(stats.ncx2.cdf(statistic, df, noncentrality))

    def solve(target: float) -> float:
        if cdf(0.0) < target:
            return 0.0
        high = max(statistic, 1.0) * 2
        while cdf(high) > target and high < _NCP_CEILING:
            high *= 2
        return float(brentq(lambda ncp: cdf(ncp) - target, 0.0, high, xtol=1e-12, rtol=1e-14))

    return solve(1 - tail), solve(tail)


def _diagnose_chi_square(analysis: Analysis) -> list[DiagnosticResult]:
    try:
        _, _, _, expected = stats.chi2_contingency(_crosstab(analysis), correction=False)
    except NotComputedError:
        return []
    return [_small_expected(float(expected.min()))]


@family(AnalysisFamily.chi_square, p_kind="omnibus", diagnose=_diagnose_chi_square)
def chi_square(analysis: Analysis) -> Estimate:
    """Cramér's V from the Pearson statistic; the interval inverts the noncentral chi-square."""
    table = _crosstab(analysis)
    statistic, p_value, df, _ = stats.chi2_contingency(table, correction=False)
    n = int(table.to_numpy().sum())
    k = min(table.shape) - 1

    def cramers_v(noncentrality: float) -> float:
        return min(1.0, math.sqrt(noncentrality / (n * k)))

    low, high = _noncentrality_bounds(float(statistic), int(df), CI_LEVEL)
    low90, high90 = _noncentrality_bounds(float(statistic), int(df), _equivalence_level(analysis))
    return _estimate(
        "cramers_v",
        cramers_v(float(statistic)),
        (cramers_v(low), cramers_v(high)),
        (cramers_v(low90), cramers_v(high90)),
        float(p_value),
        n,
        int(table.to_numpy().min()),
    )


# fisher_exact


@family(AnalysisFamily.fisher_exact, p_kind="exact")
def fisher_exact(analysis: Analysis) -> Estimate:
    """Log of the conditional maximum likelihood odds ratio, with the exact conditional interval."""
    groups = _two_groups(analysis)
    table = groups.table
    if (table.sum(axis=0) == 0).any() or (table.sum(axis=1) == 0).any():
        raise NotComputedError("levels")
    result = odds_ratio(table, kind="conditional")
    if not 0 < result.statistic < math.inf:
        raise NotComputedError("separation")

    def log_interval(level: float) -> tuple[float, float]:
        interval = result.confidence_interval(level)
        if interval.low <= 0 or interval.high == math.inf:
            raise NotComputedError("separation")
        return math.log(interval.low), math.log(interval.high)

    p_value = stats.fisher_exact(table, alternative="two-sided").pvalue
    return _estimate(
        "log_odds_ratio",
        math.log(result.statistic),
        log_interval(CI_LEVEL),
        log_interval(_equivalence_level(analysis)),
        float(p_value),
        int(table.sum()),
        int(table.min()),
    )


# two_proportion


def _diagnose_two_proportion(analysis: Analysis) -> list[DiagnosticResult]:
    try:
        table = _two_groups(analysis).table
    except NotComputedError:
        return []
    if (table.sum(axis=0) == 0).any():
        return []
    expected = np.outer(table.sum(axis=1), table.sum(axis=0)) / table.sum()
    return [_small_expected(float(expected.min()))]


@family(AnalysisFamily.two_proportion, p_kind="symmetric", diagnose=_diagnose_two_proportion)
def two_proportion(analysis: Analysis) -> Estimate:
    """Difference of event proportions, other group minus reference, with a Newcombe interval."""
    groups = _two_groups(analysis)
    if groups.ref_total == 0 or groups.other_total == 0:
        raise NotComputedError("levels")
    x1, n1 = groups.other_events, groups.other_total
    x2, n2 = groups.ref_events, groups.ref_total

    def newcombe(level: float) -> tuple[float, float]:
        low, high = confint_proportions_2indep(
            x1, n1, x2, n2, method="newcomb", compare="diff", alpha=1 - level
        )
        return float(low), float(high)

    pooled = (x1 + x2) / (n1 + n2)
    standard_error = math.sqrt(pooled * (1 - pooled) * (1 / n1 + 1 / n2))
    difference = x1 / n1 - x2 / n2
    # With no variation in the outcome both groups agree and nothing separates them.
    p_value = (
        1.0 if standard_error == 0 else 2 * float(stats.norm.sf(abs(difference) / standard_error))
    )
    return _estimate(
        "difference_of_proportions",
        difference,
        newcombe(CI_LEVEL),
        newcombe(_equivalence_level(analysis)),
        p_value,
        n1 + n2,
        int(groups.table.min()),
    )


# mcnemar


def _pairs(analysis: Analysis) -> tuple[int, int, int, int]:
    """Counts of the pair table: (both not event, first not event and second event, first event
    and second not event, both event)."""
    if len(analysis.row.outcome) != 2:
        raise NotComputedError("missing_variable")
    first_name, second_name = analysis.row.outcome
    _require_rows(analysis)
    event_level = analysis.row.event_level
    first = _is_event(_column(analysis, first_name), event_level, paired=True)
    second = _is_event(_column(analysis, second_name), event_level, paired=True)
    return (
        int((~first & ~second).sum()),
        int((~first & second).sum()),
        int((first & ~second).sum()),
        int((first & second).sum()),
    )


def _diagnose_mcnemar(analysis: Analysis) -> list[DiagnosticResult]:
    try:
        _, b, c, _ = _pairs(analysis)
    except NotComputedError:
        return []
    return [_small_expected((b + c) / 2)]


@family(AnalysisFamily.mcnemar, p_kind="exact", diagnose=_diagnose_mcnemar)
def mcnemar(analysis: Analysis) -> Estimate:
    """Log of the ratio of the two discordant counts; 0.5 is added to both when one is 0."""
    neither, b, c, both = _pairs(analysis)
    adjustment = 0.5 if b == 0 or c == 0 else 0.0
    value = math.log((b + adjustment) / (c + adjustment))
    standard_error = math.sqrt(1 / (b + adjustment) + 1 / (c + adjustment))

    def wald(level: float) -> tuple[float, float]:
        z = float(stats.norm.ppf(1 - (1 - level) / 2))
        return value - z * standard_error, value + z * standard_error

    p_value = 1.0 if b + c == 0 else float(stats.binomtest(b, b + c, 0.5).pvalue)
    return _estimate(
        "log_discordant_ratio",
        value,
        wald(CI_LEVEL),
        wald(_equivalence_level(analysis)),
        p_value,
        neither + b + c + both,
        min(neither, b, c, both),
    )
