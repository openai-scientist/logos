"""The rule that turns an estimate into a row of an interpretation table.

A table row holds the facts that must be true for it; the first row, in table order, whose every
fact holds is the verdict, else the ``otherwise`` row. The rule reads no data and adjusts no p
value: the caller says whether the p value and the equivalence p value are below the level it
uses (a family of one, or a family adjusted by Holm).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from logos_analysis.equivalence import outside_p, tost_p

#: Rows that are never matched by their conditions: the first two are fallbacks, the third is the
#: row of a result without an estimate.
UNMATCHED_KEYS = ("never", "otherwise", "estimate_available")


def direction_of(rule: Mapping[str, Any]) -> str:
    """The direction of a decision rule with its spaces removed and ``!=`` for the unequal sign."""
    return "".join(str(rule.get("direction") or "").split()).replace("≠", "!=")


def sign_fact(value: float, direction: str) -> str:
    """Whether the sign of ``value`` is the predicted one, the opposite one or neither."""
    sign = (value > 0) - (value < 0)
    if direction == ">0":
        return "predicted" if sign > 0 else "opposite" if sign < 0 else "none"
    if direction == "<0":
        return "predicted" if sign < 0 else "opposite" if sign > 0 else "none"
    if direction == "!=0":
        return "predicted" if sign != 0 else "none"
    return "none"


def tost_p_value(estimate: Mapping[str, Any], rule: Mapping[str, Any]) -> float | None:
    """The p value of the two one-sided tests against the margin of the rule, from the standard
    error of the estimate; None when the rule has no margin or the result has no standard error."""
    sesoi, se = rule.get("sesoi"), estimate.get("se")
    if sesoi is None or se is None:
        return None
    return tost_p(estimate["value"], se, sesoi, estimate.get("df"))


def outside_p_value(estimate: Mapping[str, Any], rule: Mapping[str, Any]) -> float | None:
    """The p value of the test that the effect lies outside the margin of the rule, from the
    standard error of the estimate; None when the rule has no margin or the result has no
    standard error."""
    sesoi, se = rule.get("sesoi"), estimate.get("se")
    if sesoi is None or se is None:
        return None
    return outside_p(estimate["value"], se, sesoi, estimate.get("df"))


def facts(
    estimate: Mapping[str, Any],
    rule: Mapping[str, Any],
    p_below: bool,
    tost_below: bool | None = None,
    outside_below: bool | None = None,
) -> dict[str, Any]:
    """The facts a table row can name. ``tost_below`` says whether the equivalence p value, adjusted
    for the family, is below alpha, and ``outside_below`` whether the p value of the test that the
    effect lies outside the margin is; with none (the result has no standard error) the interval
    of level 1 - 2 alpha decides, which is the same test without the adjustment."""
    low, high = estimate["ci_low"], estimate["ci_high"]
    low90, high90 = estimate["ci90_low"], estimate["ci90_high"]
    sesoi = rule.get("sesoi")
    has_margin = sesoi is not None
    equivalence_within = has_margin and -sesoi < low90 and high90 < sesoi
    equivalence_outside = has_margin and (low90 > sesoi or high90 < -sesoi)
    return {
        "p_below_adjusted_alpha": p_below,
        "sign": sign_fact(estimate["value"], direction_of(rule)),
        "interval_within_sesoi": has_margin and -sesoi < low and high < sesoi,
        "equivalence_interval_within_sesoi": equivalence_within,
        "tost_p_below_adjusted_alpha": has_margin
        and (equivalence_within if tost_below is None else tost_below),
        "interval_outside_sesoi": has_margin and (low > sesoi or high < -sesoi),
        "equivalence_interval_outside_sesoi": has_margin
        and (equivalence_outside if outside_below is None else outside_below),
    }


def row_index(table: Sequence[Mapping[str, Any]], held: Mapping[str, Any]) -> int | None:
    """The first row, in table order, whose every condition holds in ``held``; else the
    ``otherwise`` row."""
    for index, row in enumerate(table):
        condition = row.get("condition") or {}
        if any(key in condition for key in UNMATCHED_KEYS):
            continue
        if condition and all(held.get(key) == want for key, want in condition.items()):
            return index
    for index, row in enumerate(table):
        if (row.get("condition") or {}).get("otherwise"):
            return index
    return None


def verdict_at_alpha(
    estimate: Mapping[str, Any], table: Sequence[Mapping[str, Any]], rule: Mapping[str, Any]
) -> str:
    """The verdict of ``estimate`` at the level ``rule["alpha"]`` with no adjustment for a family
    (a family of one); ``inconclusive`` when no row holds, as the judge reads it."""
    alpha = rule["alpha"]
    tost, outside = tost_p_value(estimate, rule), outside_p_value(estimate, rule)
    index = row_index(
        table,
        facts(
            estimate,
            rule,
            estimate["p_value"] < alpha,
            None if tost is None else tost < alpha,
            None if outside is None else outside < alpha,
        ),
    )
    return table[index]["verdict"] if index is not None else "inconclusive"
