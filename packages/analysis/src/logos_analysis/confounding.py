"""The E-value for unmeasured confounding (VanderWeele and Ding).

This is not the betting e-value of the prior-test ledger. It is the smallest strength of
association, on the risk-ratio scale, that an unmeasured confounder would need with both the
exposure and the outcome to explain away an observed effect. The formulas follow the R package
``EValue`` (``evalues.RR``, ``evalues.OR``, ``evalues.HR``, ``evalues.MD``) and VanderWeele and
Ding, "Sensitivity analysis in observational research: introducing the E-value", Annals of
Internal Medicine 167 (2017):

- risk ratio ``rr``: ``E = rr + sqrt(rr (rr - 1))``, with ``rr`` replaced by ``1 / rr`` below 1;
- odds ratio: ``rr = or`` for a rare outcome, ``rr = sqrt(or)`` for a common one;
- hazard ratio: ``rr = hr`` for a rare outcome, otherwise
  ``rr = (1 - 0.5 ** sqrt(hr)) / (1 - 0.5 ** sqrt(1 / hr))``;
- standardized mean difference ``d`` with standard error ``se``: ``rr = exp(0.91 d)`` and the
  limits ``exp(0.91 d -+ 1.78 se)``.

The E-value of the interval is that of the limit closer to the null, and 1 when the interval
contains the null.

``observed_covariate_evalue`` is the benchmark of McGowan and Greevy, "Observed covariate E-values"
(2020), as the R package ``tipr`` computes it (``observed_covariate_e_value``): the E-value of the
ratio between the limit nearer the null of the model with every measured covariate and the same
limit of the model without one covariate. It tells how strong, on the risk-ratio scale, an
unmeasured confounder must be to move the estimate as far as leaving out that measured covariate
does.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

RatioMeasure = Literal["rr", "or", "hr"]
BenchmarkMeasure = Literal["rr", "or", "hr", "smd"]


@dataclass(frozen=True)
class ConfoundingEvalue:
    """The E-value of the point estimate and of the confidence limit closer to the null."""

    point: float
    limit: float


def _threshold(rr: float) -> float:
    if rr < 1:
        rr = 1 / rr
    return rr + math.sqrt(rr * (rr - 1))


def _to_rr(measure: RatioMeasure, value: float, rare: bool | None) -> float:
    if measure == "rr":
        return value
    if rare is None:
        raise ValueError(f"say whether the outcome is rare for an {measure} measure")
    if rare:
        return value
    if measure == "or":
        return math.sqrt(value)
    return (1 - 0.5 ** math.sqrt(value)) / (1 - 0.5 ** math.sqrt(1 / value))


def _evalue(estimate: float, lower: float, upper: float) -> ConfoundingEvalue:
    if lower > upper:
        raise ValueError("the lower limit must not exceed the upper limit")
    if not lower <= estimate <= upper:
        raise ValueError("the estimate must lie inside its interval")
    limit = 1.0 if lower <= 1 <= upper else _threshold(lower if estimate > 1 else upper)
    return ConfoundingEvalue(point=_threshold(estimate), limit=limit)


def confounding_evalue(
    measure: RatioMeasure,
    estimate: float,
    lower: float,
    upper: float,
    rare: bool | None = None,
) -> ConfoundingEvalue:
    """The E-value of a risk, odds or hazard ratio and of its confidence interval.

    ``rare`` says whether the outcome is rare (under about 15%); it is required for an odds or
    hazard ratio and ignored for a risk ratio. Every value must be positive.
    """
    if min(estimate, lower, upper) <= 0:
        raise ValueError("a ratio and its limits must be positive")
    return _evalue(*(_to_rr(measure, v, rare) for v in (estimate, lower, upper)))


def smd_confounding_evalue(estimate: float, se: float) -> ConfoundingEvalue:
    """The E-value of a standardized mean difference and its standard error.

    It uses the approximate conversion to a risk ratio of VanderWeele and Ding.
    """
    if se < 0:
        raise ValueError("the standard error must not be negative")
    return _evalue(
        math.exp(0.91 * estimate),
        math.exp(0.91 * estimate - 1.78 * se),
        math.exp(0.91 * estimate + 1.78 * se),
    )


def _benchmark_rr(measure: BenchmarkMeasure, value: float, rare: bool | None) -> float:
    if measure == "smd":
        return math.exp(0.91 * value)
    if value <= 0:
        raise ValueError("a ratio and its limits must be positive")
    return _to_rr(measure, value, rare)


def observed_covariate_evalue(
    measure: BenchmarkMeasure,
    lower: float,
    upper: float,
    lower_without: float,
    upper_without: float,
    rare: bool | None = None,
) -> float:
    """The E-value of the shift that leaving out one measured covariate causes.

    ``lower`` and ``upper`` are the limits of the model with every measured covariate and
    ``lower_without`` and ``upper_without`` those of the model without the covariate, all on the
    scale of ``measure`` (``smd`` takes a standardized mean difference). The full model's interval
    must exclude the null: the limit nearer the null is the one compared. ``rare`` is as in
    ``confounding_evalue``.
    """
    if lower > upper or lower_without > upper_without:
        raise ValueError("the lower limit must not exceed the upper limit")
    low, high, low_without, high_without = (
        _benchmark_rr(measure, v, rare) for v in (lower, upper, lower_without, upper_without)
    )
    if low > 1 and high > 1:
        bound, bound_without = low, low_without
    elif low < 1 and high < 1:
        bound, bound_without = high, high_without
    else:
        raise ValueError("the interval of the model with every covariate must exclude the null")
    if bound < 1:
        bound, bound_without = 1 / bound, 1 / bound_without
    ratio = bound_without / bound if bound < bound_without else bound / bound_without
    return ratio + math.sqrt(ratio * (ratio - 1))
