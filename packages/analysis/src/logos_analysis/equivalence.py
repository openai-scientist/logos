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
    lower, upper = _one_sided(estimate, se, margin, df)
    return max(lower, upper)


def outside_p(estimate: float, se: float, margin: float, df: float | None = None) -> float:
    """The p value of the test that the true effect lies outside the margin, against the null
    that it lies inside: the smaller of the two one-sided p values that it is above the margin or
    below minus the margin. At level alpha it is below alpha exactly when the interval of level
    1 - 2 alpha lies wholly outside the margin. The two sides cannot both reject, so its size is
    alpha plus the chance of an estimate beyond the far side, which is negligible unless the
    margin is under two standard errors. ``se`` and ``margin`` must be positive."""
    if se <= 0 or margin <= 0:
        raise ValueError("the standard error and the margin must be positive")
    below, above = _one_sided(-estimate, se, -margin, df)
    return min(below, above)


def ruled_out_p(
    estimate: float, se: float, margin: float, sign: int, df: float | None = None
) -> float:
    """The p value of the one-sided test that the true effect reaches the margin on the side of
    ``sign`` (+1 for an effect of ``margin`` or more, -1 for one of minus ``margin`` or less),
    against the null that it does. It is the non-superiority test (Lakens 2017), and at level alpha
    it is below alpha exactly when the interval of level 1 - 2 alpha ends short of the margin on
    that side. ``se`` and ``margin`` must be positive."""
    if se <= 0 or margin <= 0:
        raise ValueError("the standard error and the margin must be positive")
    lower, upper = _one_sided(estimate, se, margin, df)
    return upper if sign > 0 else lower


def _one_sided(estimate: float, se: float, margin: float, df: float | None) -> tuple[float, float]:
    """The one-sided p values against an effect at or below minus the margin and at or above the
    margin; with the estimate and the margin negated, against an effect at or above minus the
    margin and at or below the margin."""
    if df is None:
        lower = float(stats.norm.sf((estimate + margin) / se))
        upper = float(stats.norm.sf((margin - estimate) / se))
    else:
        lower = float(stats.t.sf((estimate + margin) / se, df))
        upper = float(stats.t.sf((margin - estimate) / se, df))
    return lower, upper
