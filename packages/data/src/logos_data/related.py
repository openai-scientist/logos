"""The test of the relation of two aligned columns: Pearson's correlation of two numbers, Welch's t
test (two groups) or the one-way F test (three or more) of a number across the levels of a
categorical column, Pearson's chi-square of two categorical columns (no continuity correction)."""

from __future__ import annotations

import math
import warnings

import pandas as pd
from scipy import stats

#: Why a candidate was not tested.
MOSTLY_MISSING = "mostly_missing"
CONSTANT = "constant"
MANY_LEVELS = "many_levels"
TOO_FEW_ROWS = "too_few_rows"


def _finite(p: float) -> float | None:
    return float(p) if math.isfinite(p) else None


def _numbers_by_group(number: pd.Series, group: pd.Series) -> float | None:
    parts = [number[group == level].to_numpy(dtype=float) for level in sorted(group.unique())]
    total = sum(len(p) for p in parts)
    if len(parts) < 2 or total - len(parts) < 1:
        return None
    if len(parts) == 2:
        if min(len(p) for p in parts) < 2:
            return None
        if all(p.var(ddof=1) == 0 for p in parts):
            return None
        return _finite(stats.ttest_ind(parts[0], parts[1], equal_var=False).pvalue)
    if sum(((p - p.mean()) ** 2).sum() for p in parts) == 0:
        return None
    return _finite(stats.f_oneway(*parts).pvalue)


def related_p(x: pd.Series, x_numeric: bool, c: pd.Series, c_numeric: bool) -> float | None:
    """The p value of the relation of two aligned columns without a missing cell; ``None`` when
    the test is not defined for them (no spread, a single group, too few rows)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if x_numeric and c_numeric:
            if x.nunique() < 2 or c.nunique() < 2:
                return None
            return _finite(stats.pearsonr(x.to_numpy(float), c.to_numpy(float)).pvalue)
        if x_numeric or c_numeric:
            number, group = (x, c) if x_numeric else (c, x)
            return _numbers_by_group(number, group)
        table = pd.crosstab(x, c)
        if min(table.shape) < 2:
            return None
        return _finite(stats.chi2_contingency(table.to_numpy(), correction=False).pvalue)
