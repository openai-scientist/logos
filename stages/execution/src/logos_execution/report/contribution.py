"""What an inconclusive result still contributes, stated by code from the estimate and the rule.

An interval that settles nothing still excludes sizes: the end on the side of the predicted
direction is a bound the data rule out. Every number is printed from the result; no model text
and no causal verb enters the sentence."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from logos_analysis.registry.core import CI_LEVEL
from logos_contract.words import CONTRIBUTION_NAMES

from logos_execution.report.judge import (
    _NO_INTERVAL,
    _direction,
    _sign_fact,
    below_margin,
    metric_mismatch,
)

#: The start of the sentence that states what a run speaks for.
SCOPE_PREFIX = "Scope:"
_NEEDS_DIFFERENCES = ("replication", "extension")
_TRUE_GAP_MARGINS = ("researcher", "instrument")


def _bounds(low: float, high: float, direction: str) -> str:
    """The sizes the interval rules out, on the side of the predicted direction (both sides for a
    claim of a difference in either direction or of none)."""
    if direction == ">0":
        return f"effects larger than {high:.3g}"
    if direction == "<0":
        return f"effects smaller than {low:.3g}"
    return f"effects larger than {high:.3g} and effects smaller than {low:.3g}"


def contribution(
    verdict: str, estimate: Mapping[str, Any] | None, rule: Mapping[str, Any]
) -> str | None:
    """The sentence an ``inconclusive`` main verdict carries, or None for any other verdict and
    for a result whose interval cannot be held against the rule."""
    if verdict != "inconclusive" or estimate is None:
        return None
    low, high = estimate.get("ci_low"), estimate.get("ci_high")
    if (
        low is None
        or high is None
        or not low <= estimate["value"] <= high
        or estimate["metric"] == _NO_INTERVAL
        or metric_mismatch(estimate, rule) is not None
    ):
        return None
    direction = _direction(rule)
    text = f"The {CI_LEVEL:.0%} interval rules out {_bounds(low, high, direction)}."
    if below_margin(estimate, rule) and _sign_fact(estimate["value"], direction) == "predicted":
        text += (
            f" The estimate {estimate['value']:.3g} lies in the predicted direction but is "
            f"smaller than the margin {rule['sesoi']:.3g}, and the interval "
            f"[{low:.3g}, {high:.3g}] does not exclude sizes below it."
        )
    return text


def _some_or_all(differs: int, studies: int) -> str:
    return "all" if differs >= studies else "some"


def differences(hypothesis: Mapping[str, Any], metric: str | None) -> list[str]:
    """How the run differs from the prior work of its gap, one line per difference, then one
    sentence that states the run's scope; empty when the plan hypothesis carries no prior-art
    summary. Every word comes from the summary and the run's metric; no number is printed."""
    summary = hypothesis.get("prior_art_summary")
    if not summary:
        return []
    lines: list[str] = []
    studies, differs = summary.get("studies") or 0, summary.get("population_differs") or 0
    if differs:
        lines.append(
            f"Population: {_some_or_all(differs, studies)} of the prior studies did not draw on "
            "the review population; this run reads the population of the project dataset."
        )
    measures = [str(m) for m in summary.get("measures") or []]
    if metric and measures and metric.lower() not in (m.lower() for m in measures):
        lines.append(
            f"Measure: the prior studies report {', '.join(measures)}; this run reports {metric}."
        )
    designs = [str(d).replace("_", " ") for d in summary.get("designs") or []]
    if designs:
        lines.append(
            f"Design: the prior studies used {', '.join(designs)} designs; this run analyses one "
            "existing table, whose design is how that table was collected."
        )
    kind = str(hypothesis.get("contribution_type") or "")
    named = CONTRIBUTION_NAMES.get(kind, "a claim of no stated kind")
    lines.append(
        f"{SCOPE_PREFIX} this run tests one claim, {named}, on one dataset; it speaks for "
        "the population of that dataset and not for the prior work as a whole."
    )
    return lines


def contribution_findings(hypothesis: Mapping[str, Any], lines: list[str]) -> list[str]:
    """What the contribution of one plan hypothesis lacks for its type, in plain words; empty when
    it lacks nothing. ``lines`` are the ``differences`` of the hypothesis. A finding is recorded
    and never stops a run.

    - replication and extension: the differences from the prior work are not empty;
    - any type that has differences: the last line is the scope sentence;
    - true_gap: the margin comes from the researcher or from an instrument."""
    kind = hypothesis.get("contribution_type")
    found: list[str] = []
    if kind in _NEEDS_DIFFERENCES and not lines:
        found.append(
            f"a {kind} lists how the run differs from the prior work, and no study of the "
            "literature covers this claim"
        )
    if lines and not lines[-1].startswith(SCOPE_PREFIX):
        found.append("the differences end without the sentence that states the scope of the run")
    if kind == "true_gap":
        source = (hypothesis.get("decision_rule") or {}).get("sesoi_source_kind")
        if source not in _TRUE_GAP_MARGINS:
            found.append(
                "a true gap has no study to take the margin from, so the margin should come from "
                f"the researcher or from an instrument, not from {source or 'no stated source'}"
            )
    return found
