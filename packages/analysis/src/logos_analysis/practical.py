"""The estimate of a numeric exposure on a practical scale: the change in the outcome between two
levels of the exposure that the rows show, from the slope the registry fitted.

A slope is a change per unit of the exposure, and a unit may be far from any difference that
exists between two people. The model's slope times a distance between two exposure levels is the
change between the levels, and its interval is the slope's interval times the distance (the
variance of ``d * b`` is ``d**2`` times the variance of ``b``, so the standard error and every
quantile scale with ``d``). The levels are the first and third quartile of the exposure on the
rows the model used and a distance of one standard deviation; the quantiles come from the
``marginals`` operation, through the output firewall, and are unweighted.

It is the same estimate rescaled: it has no p value and no verdict, and it changes none."""

from __future__ import annotations

import math
from typing import Any

from logos_contract.disclosure import DEFAULT_MIN_CELL
from logos_contract.jobs import Estimate
from logos_tables.firewall import screened_call

from logos_analysis.registry import Analysis

#: The metrics that are a slope per unit of a numeric exposure, with whether the scale is a log
#: odds ratio (its change is also given as an odds ratio).
_SLOPES = {"linear_coefficient": False, "log_odds_ratio": True}
RESCALED = (
    "the estimate of the main program times the distance between two exposure levels: the same "
    "estimate on another scale, with no p value and no verdict of its own"
)


def _number(shown: dict[str, Any]) -> float:
    """The number of a ``{"abs", "negative"}`` answer of the firewall."""
    return -shown["abs"] if shown["negative"] else shown["abs"]


def _levels(analysis: Analysis, exposure: str) -> dict[str, float] | str:
    """The quartiles, the mean and the standard deviation of the exposure on the analysed rows, or
    the reason there are none."""
    answer = screened_call(
        analysis.frame[[exposure]],
        "marginals",
        {
            "columns": [exposure],
            "outcomes": list(analysis.row.outcome),
            "min_cell": DEFAULT_MIN_CELL,
        },
    )
    shown = (answer.get("marginals") or {}).get(exposure) or {}
    stats = shown.get("statistics")
    if not stats or any(stats.get(k) is None for k in ("p25", "p75", "mean", "sd")):
        return "too few rows to give quartiles of the exposure"
    return {k: _number(stats[k]) for k in ("p25", "p75", "mean", "sd")}


def _rescaled(found: Estimate, distance: float) -> dict[str, Any]:
    """The change over ``distance`` and its interval; a log odds ratio also as an odds ratio."""
    change = {
        "value": found.value * distance,
        "ci_low": found.ci_low * distance,
        "ci_high": found.ci_high * distance,
    }
    if _SLOPES[found.metric]:
        change["odds_ratio"] = {k: math.exp(v) for k, v in change.items()}
    return change


def practical_scale(analysis: Analysis, found: Estimate) -> dict[str, Any] | None:
    """The change in the outcome over the interquartile distance and over one standard deviation
    of a numeric exposure, with the levels named; ``{"gap": reason}`` when the quartiles are not
    given; None when the estimate is not a slope per unit of one numeric exposure."""
    row = analysis.row
    if found.metric not in _SLOPES or len(row.exposure) != 1:
        return None
    exposure = row.exposure[0]
    column = analysis.frame.get(exposure)
    if column is None or column.dtype.kind not in "fiu" or column.nunique() < 3:
        return None
    levels = _levels(analysis, exposure)
    if isinstance(levels, str):
        return {"gap": levels}
    contrasts = [
        {
            "id": "interquartile",
            "label": f"the first to the third quartile of {exposure}",
            "from": levels["p25"],
            "to": levels["p75"],
            "distance": levels["p75"] - levels["p25"],
        },
        {
            "id": "one_sd",
            "label": f"one standard deviation of {exposure}, from its mean",
            "from": levels["mean"],
            "to": levels["mean"] + levels["sd"],
            "distance": levels["sd"],
        },
    ]
    return {
        "exposure": exposure,
        "metric": found.metric,
        "per_unit": {"value": found.value, "ci_low": found.ci_low, "ci_high": found.ci_high},
        "n_used": found.n_used,
        "contrasts": [
            {**c, **_rescaled(found, c["distance"])} for c in contrasts if c["distance"] > 0
        ],
        "derived_from": RESCALED,
    }
