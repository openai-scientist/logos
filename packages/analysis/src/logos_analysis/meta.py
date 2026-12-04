"""Effect sizes on a common scale and their random-effects pool.

``to_scale`` puts one reported effect (a value and its confidence interval) on the scale where
studies add: the log of a ratio, a standardised mean difference, Fisher's z of a correlation, or a
plain difference. ``pool`` combines such effects with the DerSimonian-Laird random-effects model
and always returns the heterogeneity of the studies, never a pooled number alone. Nothing here
decides whether studies are alike enough to pool; the caller says so and reads the heterogeneity.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

from scipy import stats

Scale = Literal["log_ratio", "smd", "fisher_z", "difference"]
SCALES: tuple[Scale, ...] = ("log_ratio", "smd", "fisher_z", "difference")

#: The confidence level a reported interval is read at: one source states it only rarely.
_Z95 = stats.norm.ppf(0.975)


@dataclass(frozen=True)
class OnScale:
    """One effect on its scale: the estimate ``y`` and its standard error ``se``."""

    y: float
    se: float


def to_scale(
    scale: Scale,
    value: float | None,
    ci_low: float | None,
    ci_high: float | None,
    *,
    reverse: bool = False,
    level: float = 0.95,
) -> OnScale | str:
    """The effect on ``scale``, or the reason it cannot be put there. The standard error comes
    from the width of the interval read at confidence ``level`` (95% unless the source says
    otherwise); a missing number is a reason, never a
    guess. ``reverse`` reads the effect the other way round (1/OR, -d), for studies that report
    the outcome with the opposite orientation."""
    if scale not in SCALES:
        return f"unknown scale {scale!r}"
    if not 0 < level < 1:
        return "the confidence level must be between 0 and 1"
    if value is None or ci_low is None or ci_high is None:
        return "it has no value with both ends of its confidence interval"
    if not ci_low <= value <= ci_high:
        return "its value lies outside its confidence interval"
    if scale == "log_ratio":
        if ci_low <= 0:
            return "a ratio and its interval must be above zero"
        y, lo, hi = math.log(value), math.log(ci_low), math.log(ci_high)
    elif scale == "fisher_z":
        if not (ci_low > -1 and ci_high < 1):
            return "a correlation and its interval must lie between -1 and 1"
        y, lo, hi = math.atanh(value), math.atanh(ci_low), math.atanh(ci_high)
    else:
        y, lo, hi = value, ci_low, ci_high
    se = (hi - lo) / (2 * stats.norm.ppf(0.5 + level / 2))
    if not se > 0:
        return "its confidence interval has no width"
    return OnScale(-y if reverse else y, se)


def from_scale(scale: Scale, y: float) -> float:
    """An estimate or an interval end on ``scale``, back on the reported scale."""
    if scale == "log_ratio":
        return math.exp(y)
    if scale == "fisher_z":
        return math.tanh(y)
    return y


@dataclass(frozen=True)
class Pooled:
    """The random-effects pool and the heterogeneity of the studies behind it, all on the scale
    of the studies (``estimate`` and the interval) except ``i2`` and the p value."""

    k: int
    estimate: float
    se: float
    ci_low: float
    ci_high: float
    #: Between-study variance (DerSimonian-Laird) and the share of the total variation it makes up.
    tau2: float
    i2: float
    #: Cochran's Q, its degrees of freedom and its p value.
    q: float
    q_df: int
    q_p: float
    #: The interval the effect of a new study would fall in; None below three studies.
    prediction_low: float | None
    prediction_high: float | None


def pool(effects: list[OnScale]) -> Pooled:
    """The DerSimonian-Laird random-effects pool of at least two effects on one scale. The
    interval is the normal one; the prediction interval uses ``k - 2`` degrees of freedom."""
    k = len(effects)
    if k < 2:
        raise ValueError("a pool needs at least two effects")
    w = [1 / e.se**2 for e in effects]
    total = sum(w)
    fixed = sum(wi * e.y for wi, e in zip(w, effects, strict=True)) / total
    q = sum(wi * (e.y - fixed) ** 2 for wi, e in zip(w, effects, strict=True))
    df = k - 1
    c = total - sum(wi**2 for wi in w) / total
    tau2 = max(0.0, (q - df) / c)
    wr = [1 / (e.se**2 + tau2) for e in effects]
    wsum = sum(wr)
    est = sum(wi * e.y for wi, e in zip(wr, effects, strict=True)) / wsum
    se = math.sqrt(1 / wsum)
    low = high = None
    if k >= 3:
        half = stats.t.ppf(0.975, k - 2) * math.sqrt(tau2 + se**2)
        low, high = est - half, est + half
    return Pooled(
        k=k,
        estimate=est,
        se=se,
        ci_low=est - _Z95 * se,
        ci_high=est + _Z95 * se,
        tau2=tau2,
        i2=max(0.0, (q - df) / q) if q > 0 else 0.0,
        q=q,
        q_df=df,
        q_p=float(stats.chi2.sf(q, df)),
        prediction_low=low,
        prediction_high=high,
    )
