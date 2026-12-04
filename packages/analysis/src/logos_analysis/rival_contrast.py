"""The contrast that tells a hypothesis from a rival: which results favour each, and how well.

The design stage locks, for a rival, a quantity (the estimate of one program), the rows it is read
on and, for each explanation, the region of results that favours it: a closed interval on the
estimate, open at an end left out, with the value the explanation expects. Two regions that
overlap tell nothing apart, so that one thing is checked; the regions need not touch, and a result
between them is unresolved. The estimate is taken to be normal about the value an explanation
expects, with the standard error the design has on those rows, so the share of results that fall in
each region is a closed form. The execution stage reads the interval of the computed estimate
against the locked regions. Nothing here says which explanation is right: it states where a result
falls and how often each world would put one there."""

from __future__ import annotations

import math
from typing import Any

#: The only quantity a program gives: its estimate.
QUANTITY = "estimate"
ROWS = ("exploration", "confirmation")
HYPOTHESIS, RIVAL, UNRESOLVED = "hypothesis", "rival", "unresolved"
#: The level of the interval the execution stage reads against the regions (95%).
Z95 = 1.959964
METHOD = "estimate normal about the expected value, standard error of the design on those rows"
ASSUMPTIONS = [
    "for confirmation, usable fractions and information per usable row are similar across splits",
    "the estimate is normal about the value the agent expected for each explanation",
    "the expected effects are the agent's choice; the shares are conditional on them and on the "
    "standard error",
]


def _bounds(region: dict[str, Any]) -> tuple[float, float]:
    low, high = region.get("low"), region.get("high")
    return (-math.inf if low is None else float(low), math.inf if high is None else float(high))


def problem(contrast: dict[str, Any]) -> str | None:
    """Why the contrast cannot be locked, or None: a quantity that is no output of a program, rows
    the plan does not name, a region with no width, or two regions that overlap."""
    if contrast.get("quantity") != QUANTITY:
        return f"the quantity is the {QUANTITY} of the design; {contrast.get('quantity')!r} is not"
    if contrast.get("rows") not in ROWS:
        return f"the rows are one of {', '.join(ROWS)}"
    spans = {}
    for name in (HYPOTHESIS, RIVAL):
        low, high = _bounds(contrast.get(name) or {})
        if not low < high:
            return f"the region of the {name} has no width"
        if not math.isfinite(float(contrast[name].get("expected", math.nan))):
            return f"the value the {name} expects must be a finite number"
        spans[name] = (low, high)
    (h_low, h_high), (r_low, r_high) = spans[HYPOTHESIS], spans[RIVAL]
    if not (h_high < r_low or r_high < h_low):
        return "the two regions overlap, so a result in the overlap favours neither explanation"
    return None


def _cdf(x: float, mean: float, se: float) -> float:
    return (
        0.5 * (1 + math.erf((x - mean) / (se * math.sqrt(2)))) if math.isfinite(x) else float(x > 0)
    )


def _shares(contrast: dict[str, Any], mean: float, se: float) -> dict[str, float]:
    """The share of estimates whose whole interval ``reading`` puts in each region: the estimate
    must lie ``Z95`` standard errors inside the ends, so a region narrower than the interval
    holds none."""
    found = {}
    for name in (HYPOTHESIS, RIVAL):
        low, high = _bounds(contrast[name])
        low, high = low + Z95 * se, high - Z95 * se
        found[name] = max(0.0, _cdf(high, mean, se) - _cdf(low, mean, se)) if low < high else 0.0
    found[UNRESOLVED] = max(0.0, 1.0 - found[HYPOTHESIS] - found[RIVAL])
    return found


def discrimination(contrast: dict[str, Any], se: float) -> dict[str, Any]:
    """How often each world puts the estimate in each region at standard error ``se``. ``power`` is
    the mean over the two worlds of the share read correctly, with unresolved results counted
    against that share. Identical distributions give at most 0.5. A
    result reads in a region only when its whole 95% interval lies in it (``reading``)."""
    if not se > 0 or not math.isfinite(se):
        raise ValueError("the standard error must be above zero")
    in_hypothesis_world = _shares(contrast, float(contrast[HYPOTHESIS]["expected"]), se)
    in_rival_world = _shares(contrast, float(contrast[RIVAL]["expected"]), se)
    return {
        "se": se,
        "hypothesis_world": in_hypothesis_world,
        "rival_world": in_rival_world,
        "power": (in_hypothesis_world[HYPOTHESIS] + in_rival_world[RIVAL]) / 2,
        "method": METHOD,
        "assumptions": ASSUMPTIONS,
    }


def reading(contrast: dict[str, Any], ci_low: float, ci_high: float) -> str:
    """The region the interval of a result falls in: ``hypothesis`` or ``rival`` when the whole
    interval lies in that region, else ``unresolved``."""
    for name in (HYPOTHESIS, RIVAL):
        low, high = _bounds(contrast[name])
        if low <= ci_low and ci_high <= high:
            return name
    return UNRESOLVED
