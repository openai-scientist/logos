"""The confounding E-value of a linear coefficient on a causal claim."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

# Converts a standardised mean difference to an approximate risk ratio (VanderWeele and Ding).
_RR_SLOPE = 0.91
_LINEAR_METRIC = "linear_coefficient"


def _evalue_of(d: float) -> float:
    risk_ratio = math.exp(_RR_SLOPE * abs(d))
    return risk_ratio + math.sqrt(risk_ratio * (risk_ratio - 1))


def confounding_evalue(
    estimate: Mapping[str, Any] | None, outcome_sd: float | None, claim_type: str = "causal"
) -> dict[str, float] | None:
    """The strength of association an unmeasured confounder needs with both exposure and outcome
    to explain the estimate away: ``point`` for the estimate, ``interval`` for the limit of the
    interval nearest zero (1 when the interval crosses zero), and ``d``, the estimate in units of
    the outcome's standard deviation. None unless the claim is causal, the metric is a linear
    coefficient and the outcome has a positive standard deviation."""
    if claim_type != "causal" or not estimate or estimate.get("metric") != _LINEAR_METRIC:
        return None
    if outcome_sd is None or outcome_sd <= 0:
        return None
    value, low, high = estimate["value"], estimate["ci_low"], estimate["ci_high"]
    nearest = 0.0 if low <= 0 <= high else min(abs(low), abs(high))
    return {
        "point": _evalue_of(value / outcome_sd),
        "interval": 1.0 if nearest == 0.0 else _evalue_of(nearest / outcome_sd),
        "d": value / outcome_sd,
    }
