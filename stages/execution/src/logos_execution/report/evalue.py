"""The confounding E-value of an estimate (VanderWeele and Ding, 2017).

It is given for a causal claim and for an association claim: for an association it measures how
robust the association is to unmeasured confounding, it does not state a cause. A prediction has
no exposure to confound.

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

The formulas live in ``logos_analysis.confounding``, tested against the R package ``EValue``; this
module reads the estimate onto the scale a calculator takes and names the measure it used
(``smd`` or ``or``).
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from logos_analysis.confounding import confounding_evalue as ratio_evalue
from logos_analysis.confounding import smd_confounding_evalue
from logos_contract.artifacts import AnalysisFamily

# Standard errors of d from the estimate to each limit that the calculator assumes: its limits are
# exp(0.91 d -+ 1.78 se).
_LIMIT_Z = 1.78 / 0.91
#: The outcome share from which an odds ratio no longer stands for a risk ratio.
COMMON_OUTCOME = 0.15
_CONTINUOUS_METRICS = ("linear_coefficient", "mean_difference")
_ODDS_METRIC = "log_odds_ratio"
#: The families whose estimate the calculators read: a coefficient, a mean difference and a log
#: odds ratio. Any other family has no E-value here and its gap names it.
EVALUE_FAMILIES = frozenset(
    {
        AnalysisFamily.linear_regression,
        AnalysisFamily.mean_difference,
        AnalysisFamily.logistic_regression,
    }
)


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


def _gap(reason: str) -> dict[str, Any]:
    return {"gap": reason}


def confounding_evalue(
    estimate: Mapping[str, Any] | None,
    outcome_sd: float | None,
    claim_type: str = "causal",
    contrast: Contrast | None = None,
    family: str | None = None,
) -> dict[str, Any] | None:
    """The strength of association an unmeasured confounder needs with both exposure and outcome
    to explain the estimate away: ``point`` for the estimate, ``interval`` for the limit of the
    interval nearest zero (1 when the interval crosses zero) and ``contrast``, the contrast in
    words. A difference in a continuous outcome also gives ``d``, the contrast in units of the
    outcome's standard deviation; a log odds ratio gives ``conversion``, the rule that turned the
    odds ratio into a risk ratio.

    None when there is no estimate. ``{"gap": reason}`` when no value can be given: the claim is a
    prediction, the family has no E-value here (the reason names it), the contrast is unknown, or
    the outcome has no standard deviation or event rate to read it on."""
    if not estimate:
        return None
    if claim_type == "prediction":
        return _gap("a prediction has no exposure to confound, so no E-value is read for it")
    metric = estimate.get("metric")
    if family is not None and family not in EVALUE_FAMILIES:
        return _gap(
            f"no E-value is given for the {family} family (metric {metric}); it is given for "
            "linear regression, logistic regression and mean difference"
        )
    if metric not in (*_CONTINUOUS_METRICS, _ODDS_METRIC):
        return _gap(
            f"the E-value is given for a coefficient, a mean difference and a log odds ratio, "
            f"not for {metric}"
        )
    if contrast is None or not contrast.scale > 0:
        return _gap("the exposure contrast could not be read from the analysed rows")
    value, low, high = (contrast.scale * estimate[k] for k in ("value", "ci_low", "ci_high"))
    nearest = 0.0 if low <= 0 <= high else min(abs(low), abs(high))
    if not low <= value <= high:
        return _gap("the interval does not contain the estimate")
    if metric in _CONTINUOUS_METRICS:
        if outcome_sd is None or outcome_sd <= 0:
            return _gap("the outcome has no positive standard deviation to standardise the effect")
        # The calculator puts the limits of d at 1.78 standard errors on the log risk-ratio scale.
        # The standard error below makes those limits the interval of the estimate: the limit
        # nearest zero when the interval excludes zero, else the farther limit.
        reach = max(value - low, high - value) if nearest == 0.0 else abs(value) - nearest
        found = smd_confounding_evalue(value / outcome_sd, reach / outcome_sd / _LIMIT_Z)
        extra: dict[str, Any] = {"measure": "smd", "d": value / outcome_sd}
    else:
        if contrast.event_rate is None:
            return _gap("the share of rows with the outcome event could not be read")
        rare = contrast.event_rate < COMMON_OUTCOME
        found = ratio_evalue("or", math.exp(value), math.exp(low), math.exp(high), rare)
        extra = {
            "measure": "or",
            "conversion": (
                f"outcome event in {contrast.event_rate:.0%} of rows, below 15%: the odds ratio "
                "stands for the risk ratio (a rare outcome is assumed)"
                if rare
                else f"outcome event in {contrast.event_rate:.0%} of rows, 15% or more: the "
                "risk ratio is the square root of the odds ratio"
            ),
        }
    return {"point": found.point, "interval": found.limit, "contrast": contrast.words, **extra}
