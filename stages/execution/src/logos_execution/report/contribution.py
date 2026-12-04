"""How the run differs from the prior work of its gap, from the plan's prior-art summary: one line
per difference and the line that states what the run speaks for. No number is printed."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from logos_contract.words import CONTRIBUTION_NAMES

#: The start of the sentence that states what a run speaks for.
SCOPE_PREFIX = "Scope:"
_NEEDS_DIFFERENCES = ("replication", "extension")
_TRUE_GAP_MARGINS = ("researcher", "instrument")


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
    if kind == "user_defined" and hypothesis.get("approved_by") == "researcher":
        named = "a claim the review proposed and you chose to test"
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
