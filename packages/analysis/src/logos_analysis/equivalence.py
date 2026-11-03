"""The equivalence test: two one-sided tests of an estimate against a margin."""

from __future__ import annotations

from scipy import stats


def tost_p(estimate: float, se: float, margin: float, df: float | None = None) -> float:
    """The p value of the two one-sided tests that the true effect lies inside (-margin, margin).

    It is the larger of the two one-sided p values, on the t distribution with ``df`` degrees of
    freedom or, with no ``df``, on the normal distribution. At level alpha it is below alpha
    exactly when the interval of level 1 - 2 alpha lies inside the margin. ``se`` and ``margin``
    must be positive.
    """
    if se <= 0 or margin <= 0:
        raise ValueError("the standard error and the margin must be positive")
    if df is None:
        lower = float(stats.norm.sf((estimate + margin) / se))
        upper = float(stats.norm.sf((margin - estimate) / se))
    else:
        lower = float(stats.t.sf((estimate + margin) / se, df))
        upper = float(stats.t.sf((margin - estimate) / se, df))
    return max(lower, upper)
