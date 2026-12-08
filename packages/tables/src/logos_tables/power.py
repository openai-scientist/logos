"""Power and the smallest detectable effect, one function for each test family, the one place they
are computed. Every function computes from the numbers it is given and assesses nothing about a
plan.

- ``t_power``, ``two_sample_t_power``, ``two_sample_t_mde``: the noncentral t distribution; the
  pooled two-sample test and, with the noncentrality ``d * sqrt(n)``, the one-sample and paired t
  tests. These are exact for normal outcomes (``pwr.t.test``, ``pwr.t2n.test`` of the R package
  pwr).
- ``f_test_power``: the F test of a partial R squared (``pwr.f2.test``), by the noncentral F.
- ``slope_power``, ``slope_mde``, ``slope_partial_r2``: the slope of a continuous exposure beside
  covariates, in outcome units per exposure unit, through its partial R squared and the F test
  above.
- ``correlation_mde``: the smallest |r| a test of zero correlation detects, by the Fisher z
  approximation (``pwr.r.test``): the z transform of r has standard error ``1 / sqrt(n - 3)``.
- ``normal_power``, ``normal_shift``: a z test whose statistic has mean ``shift`` standard errors,
  both tails counted (``pwr.norm.test``). It is the approximation to use when only a standard
  error is known, and the base of the two-group normal approximations below and of ``scale_power``.
- ``normal_two_group_mde``, ``normal_two_group_rows``: the normal approximation of the two-group
  test, the screen a table is sized by before any outcome is chosen.
"""

from __future__ import annotations

import math
from collections.abc import Callable


def _tails(alpha: float, two_sided: bool) -> float:
    return alpha / 2 if two_sided else alpha


def t_power(noncentrality: float, df: float, alpha: float, two_sided: bool = True) -> float:
    """The power of a t test of ``df`` degrees of freedom at level ``alpha`` when its statistic
    has the noncentral t distribution with ``noncentrality``; a positive noncentrality is an
    effect in the direction tested."""
    from scipy.stats import nct, t  # lazy: scipy dominates import time

    critical = float(t.isf(_tails(alpha, two_sided), df))
    upper = nct.sf(critical, df, noncentrality)
    lower = nct.cdf(-critical, df, noncentrality) if two_sided else 0.0
    # scipy returns nan at a very large noncentrality: the upper tail is then 1, the lower 0
    return float((1.0 if math.isnan(upper) else upper) + (0.0 if math.isnan(lower) else lower))


def two_sample_t_power(d: float, n1: int, n2: int, alpha: float, two_sided: bool = True) -> float:
    """The power of the pooled two-sample t test at the standardized difference ``d``."""
    return t_power(d / math.sqrt(1 / n1 + 1 / n2), n1 + n2 - 2, alpha, two_sided)


def two_sample_t_mde(
    n1: int, n2: int, alpha: float, power: float, two_sided: bool = True
) -> float | None:
    """The smallest standardized difference the pooled two-sample t test detects with ``power``;
    ``None`` when ``power`` does not exceed the level, so no effect is the smallest. Raises
    ``ValueError`` when the power is out of reach at these sizes."""
    from scipy.optimize import brentq  # lazy: scipy dominates import time

    def at(d: float) -> float:
        return two_sample_t_power(d, n1, n2, alpha, two_sided)

    if at(0.0) >= power:
        return None
    high = 1.0
    while at(high) < power:
        high *= 2
        if high > 1e6:
            raise ValueError("target power is unattainable at the stated sample")
    return float(brentq(lambda d: at(d) - power, 0.0, high, xtol=1e-10))


def f_test_power(r2: float, df_num: int, df_den: int, alpha: float) -> float:
    """The power of the F test of ``df_num`` and ``df_den`` degrees of freedom at level ``alpha``
    against a partial R squared ``r2``; the noncentrality is ``r2 / (1 - r2)`` times the total
    degrees of freedom plus one."""
    from scipy import stats  # lazy: scipy dominates import time

    f2 = r2 / (1.0 - r2)
    critical = stats.f.isf(alpha, df_num, df_den)
    return float(stats.ncf.sf(critical, df_num, df_den, f2 * (df_num + df_den + 1)))


def slope_partial_r2(
    slope: float,
    sd_y: float,
    sd_x: float,
    r2_x_covariates: float = 0.0,
    r2_y_covariates: float = 0.0,
) -> float:
    """The partial R squared of a regression slope of ``slope`` outcome units per exposure unit.
    Once the covariates are taken out, the exposure has variance
    ``sd_x ** 2 * (1 - r2_x_covariates)`` (the variance inflation) and the outcome
    ``sd_y ** 2 * (1 - r2_y_covariates)``, so the partial R squared is
    the first over the second times ``slope ** 2``. Raises ``ValueError`` when the stated
    numbers cannot belong to one population (a partial R squared of 1 or more)."""
    if sd_y <= 0 or sd_x <= 0 or not (0 <= r2_x_covariates < 1 and 0 <= r2_y_covariates < 1):
        raise ValueError("sds must be positive and covariate R squared in [0, 1)")
    partial = slope**2 * sd_x**2 * (1 - r2_x_covariates) / (sd_y**2 * (1 - r2_y_covariates))
    if partial >= 1:
        raise ValueError("the slope explains all of the outcome variance left by the covariates")
    return partial


def _slope_reach(partial: float, df_den: int, alpha: float, two_sided: bool) -> float:
    """The power at a partial R squared: the F test of one slope when two-sided, and the
    one-sided t test (the same statistic, its sign kept) otherwise."""
    if two_sided:
        return f_test_power(partial, 1, df_den, alpha)
    f2 = partial / (1.0 - partial)
    return t_power(math.sqrt(f2 * (df_den + 2)), df_den, alpha, two_sided=False)


def slope_power(
    slope: float,
    n: int,
    alpha: float,
    n_covariates: int,
    sd_y: float,
    sd_x: float,
    r2_x_covariates: float = 0.0,
    r2_y_covariates: float = 0.0,
    two_sided: bool = True,
) -> float:
    """The power of the test of one regression slope (a continuous exposure) beside
    ``n_covariates`` covariates, from ``n`` rows at level ``alpha``. ``slope`` is in outcome units
    per exposure unit; ``sd_y`` and ``sd_x`` are the standard deviations of the outcome and the
    exposure, in the same units. ``r2_x_covariates`` (the R squared of the exposure on the
    covariates) and ``r2_y_covariates`` (the R squared of the outcome on the covariates) default to
    0, the case of no covariate help. Two-sided it is ``f_test_power`` at one numerator and ``n -
    n_covariates - 2`` denominator degrees of freedom, the ``pwr.f2.test`` call with ``u = 1``,
    ``v = n - n_covariates - 2`` and ``f2 = r2 / (1 - r2)`` for the partial R squared of
    ``slope_partial_r2``; one-sided it is the t test of the same noncentrality, counting only an
    estimate on the side of the slope's sign.
    """
    df_den = n - n_covariates - 2
    if df_den < 1:
        raise ValueError("too few rows for the slope and its covariates")
    partial = slope_partial_r2(slope, sd_y, sd_x, r2_x_covariates, r2_y_covariates)
    return _slope_reach(partial, df_den, alpha, two_sided)


def slope_mde(
    n: int,
    alpha: float,
    power: float,
    n_covariates: int,
    sd_y: float,
    sd_x: float,
    r2_x_covariates: float = 0.0,
    r2_y_covariates: float = 0.0,
    two_sided: bool = True,
) -> float | None:
    """The smallest |slope|, in outcome units per exposure unit, the test of ``slope_power``
    detects with ``power``; the inverse of ``slope_power`` in the slope. ``None`` when ``power``
    does not exceed the level, so no slope is the smallest."""
    from scipy.optimize import brentq  # lazy: scipy dominates import time

    if power <= alpha:
        return None
    df_den = n - n_covariates - 2
    if df_den < 1:
        raise ValueError("too few rows for the slope and its covariates")
    partial = float(
        brentq(
            lambda r2: _slope_reach(r2, df_den, alpha, two_sided) - power,
            1e-12,
            1 - 1e-12,
            xtol=1e-14,
        )
    )
    scale = sd_y**2 * (1 - r2_y_covariates) / (sd_x**2 * (1 - r2_x_covariates))
    return math.sqrt(partial * scale)


def normal_power(shift: float, alpha: float, two_sided: bool = True) -> float:
    """The power of a z test at level ``alpha`` whose statistic has mean ``shift`` (the effect over
    its standard error), both tails counted when two-sided."""
    from scipy.stats import norm  # lazy: scipy dominates import time

    critical = float(norm.isf(_tails(alpha, two_sided)))
    power = float(norm.cdf(shift - critical))
    return power + float(norm.cdf(-shift - critical)) if two_sided else power


def normal_shift(power: float, alpha: float, two_sided: bool = True) -> float:
    """The shift (effect over standard error) at which ``normal_power`` is ``power``, the inverse
    of ``normal_power``. Zero when ``power`` does not exceed ``alpha``: no effect is the smallest.
    """
    from scipy.optimize import brentq  # lazy: scipy dominates import time
    from scipy.stats import norm

    if power <= alpha:
        return 0.0
    if not two_sided:
        return float(norm.isf(alpha) + norm.ppf(power))
    return float(brentq(lambda s: normal_power(s, alpha) - power, 0.0, 50.0, xtol=1e-12))


def scale_power(power: float, alpha: float, factor: float, edge: float = 1e-9) -> float:
    """The power of a two-sided z test after its shift is multiplied by ``factor``, given that it
    is ``power`` now: a standard error ``f`` times larger is ``factor = 1 / f``, and ``k`` times
    the rows is ``factor = sqrt(k)``. ``power`` is clipped ``edge`` from 0 and 1, so a measured 1.0
    gives the lowest power it can stand for."""
    kept = min(max(power, edge), 1.0 - edge)
    return normal_power(normal_shift(kept, alpha) * factor, alpha)


def scale_effect(
    effect: float, power: float, alpha: float, target: float, edge: float = 1e-9
) -> float | None:
    """The effect a two-sided z test detects with power ``target``, given its power at ``effect``:
    the shift is proportional to the effect. ``power`` is clipped as in ``scale_power``. ``None``
    when ``power`` does not exceed ``alpha``, so there is no positive shift to scale."""
    have = normal_shift(min(max(power, edge), 1.0 - edge), alpha)
    return effect * normal_shift(target, alpha) / have if have > 0 else None


def correlation_mde(n: int, alpha: float, power: float, two_sided: bool = True) -> float | None:
    """The smallest |r| detected with ``power`` at level ``alpha`` from ``n`` rows, by the Fisher z
    approximation; ``None`` when the target power does not exceed the level."""
    if n <= 3:
        raise ValueError("a correlation test needs more than 3 rows")
    z = normal_shift(power, alpha, two_sided)
    if z <= 0:
        return None
    return math.tanh(z / math.sqrt(n - 3))


def normal_two_group_mde(n_one: float, n_other: float, alpha: float, power: float) -> float:
    """The smallest standardized difference two groups of these sizes detect, by the normal
    approximation of the two-group test, whose shift is ``d / sqrt(1 / n1 + 1 / n2)``."""
    return normal_shift(power, alpha) * math.sqrt(1 / n_one + 1 / n_other)


def normal_two_group_rows(
    effect_size: float, alpha: float, power: float, share: float = 0.5
) -> int:
    """Rows, both groups together, for the normal approximation of the two-group test to detect
    ``effect_size``; ``share`` is the part of the rows in the smaller group (0.5 is two equal
    groups, a smaller share needs more rows). The inverse of ``normal_two_group_mde`` in the rows.
    """
    return 2 * math.ceil(
        (normal_shift(power, alpha) / effect_size) ** 2 / (2 * share * (1 - share))
    )


def smallest_count(at: Callable[[int], float], target: float) -> int:
    """The smallest count of at least 2 whose power ``at(count)`` reaches ``target``, for a power
    that rises with the count: the search doubles an upper bound, then bisects. Raises
    ``ValueError`` when the count would pass 2 ** 30."""
    if not 0 < target < 1:
        raise ValueError("target power must be in (0, 1)")
    low, high = 2, 2
    while at(high) < target:
        high *= 2
        if high > 2**30:
            raise ValueError("required sample exceeds supported search range")
    while low < high:
        middle = (low + high) // 2
        if at(middle) >= target:
            high = middle
        else:
            low = middle + 1
    return low
