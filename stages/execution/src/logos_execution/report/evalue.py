"""The confounding E-value of an estimate on a causal claim (VanderWeele and Ding, 2017).

The E-value of a risk ratio RR >= 1 is RR + sqrt(RR (RR - 1)); a ratio below 1 is inverted first.
Other effect measures are turned into an approximate risk ratio, as the paper's second table
gives them:

- a difference in a continuous outcome, as the standardised effect d (the difference over the
  standard deviation of the outcome): RR is about exp(0.91 d);
- an odds ratio of a rare outcome (below 15%): RR is about OR;
- an odds ratio of a common outcome: RR is about sqrt(OR).

An estimate is only on a scale the E-value can read once it names a contrast: the coefficient of
a numeric exposure changes with the unit of the exposure, so it is taken for one standard
deviation of the exposure; a binary or categorical exposure keeps the contrast it was fitted on.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

# Converts a standardised mean difference to an approximate risk ratio (VanderWeele and Ding).
_RR_SLOPE = 0.91
#: The outcome share from which an odds ratio no longer stands for a risk ratio.
COMMON_OUTCOME = 0.15
_CONTINUOUS_METRICS = ("linear_coefficient", "mean_difference")
_ODDS_METRIC = "log_odds_ratio"


@dataclass(frozen=True)
class Contrast:
    """The exposure contrast an estimate is read on.

    ``scale`` multiplies the estimate and its limits to put them on the contrast: the standard
    deviation of a numeric exposure, 1 for the contrast of a categorical exposure as fitted and
    the distance between its two values for a two-valued number. ``words`` states the contrast.
    ``event_rate`` is the share of rows with the outcome event, for a log odds ratio."""

    words: str
    scale: float
    event_rate: float | None = None


def _evalue_of_ratio(risk_ratio: float) -> float:
    risk_ratio = max(risk_ratio, 1 / risk_ratio)
    return risk_ratio + math.sqrt(risk_ratio * (risk_ratio - 1))


def _gap(reason: str) -> dict[str, Any]:
    return {"gap": reason}


def confounding_evalue(
    estimate: Mapping[str, Any] | None,
    outcome_sd: float | None,
    claim_type: str = "causal",
    contrast: Contrast | None = None,
) -> dict[str, Any] | None:
    """The strength of association an unmeasured confounder needs with both exposure and outcome
    to explain the estimate away: ``point`` for the estimate, ``interval`` for the limit of the
    interval nearest zero (1 when the interval crosses zero) and ``contrast``, the contrast in
    words. A difference in a continuous outcome also gives ``d``, the contrast in units of the
    outcome's standard deviation; a log odds ratio gives ``conversion``, the rule that turned the
    odds ratio into a risk ratio.

    None unless the claim is causal and there is an estimate. ``{"gap": reason}`` when the claim is
    causal and no value can be given: the metric has no E-value here, the contrast is unknown, or
    the outcome has no standard deviation or event rate to read it on."""
    if claim_type != "causal" or not estimate:
        return None
    metric = estimate.get("metric")
    if metric not in (*_CONTINUOUS_METRICS, _ODDS_METRIC):
        return _gap(
            f"the E-value is given for a coefficient, a mean difference and a log odds ratio, "
            f"not for {metric}"
        )
    if contrast is None or not contrast.scale > 0:
        return _gap("the exposure contrast could not be read from the analysed rows")
    value, low, high = (contrast.scale * estimate[k] for k in ("value", "ci_low", "ci_high"))
    nearest = 0.0 if low <= 0 <= high else min(abs(low), abs(high))
    if metric in _CONTINUOUS_METRICS:
        if outcome_sd is None or outcome_sd <= 0:
            return _gap("the outcome has no positive standard deviation to standardise the effect")

        def ratio(effect: float) -> float:
            return math.exp(_RR_SLOPE * abs(effect) / outcome_sd)

        extra: dict[str, Any] = {"d": value / outcome_sd}
    else:
        if contrast.event_rate is None:
            return _gap("the share of rows with the outcome event could not be read")
        rare = contrast.event_rate < COMMON_OUTCOME
        power = 1.0 if rare else 0.5

        def ratio(effect: float) -> float:
            return math.exp(power * abs(effect))

        extra = {
            "conversion": (
                f"outcome event in {contrast.event_rate:.0%} of rows, below 15%: the odds ratio "
                "stands for the risk ratio (a rare outcome is assumed)"
                if rare
                else f"outcome event in {contrast.event_rate:.0%} of rows, 15% or more: the "
                "risk ratio is the square root of the odds ratio"
            )
        }
    return {
        "point": _evalue_of_ratio(ratio(value)),
        "interval": 1.0 if nearest == 0.0 else _evalue_of_ratio(ratio(nearest)),
        "contrast": contrast.words,
        **extra,
    }
