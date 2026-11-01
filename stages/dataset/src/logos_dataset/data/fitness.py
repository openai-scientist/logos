"""Whether a source fits the question: decided by rules over the question map."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from logos_contract.handoff import Fitness

from logos_dataset.data.split import SplitDecision

_DECLARED_REPEATS = (
    "the source is {}: rows of one unit are treated as independent, so intervals may be too "
    "narrow; keep one row per unit or read the intervals with care"
)
_ATTRIBUTE_LIMITS = (
    ("measurement", "self_report", "self_report", "self-reported answers"),
    ("design", "cross_section", "cross_section", "one cross-section"),
    ("sampling", "self_selected", "self_selected", "self-selected sample"),
    ("design", "panel", "not_independent_rows", _DECLARED_REPEATS.format("a panel")),
    (
        "design",
        "repeated_cross_section",
        "not_independent_rows",
        _DECLARED_REPEATS.format("repeated cross-sections"),
    ),
)


def _repeat_reason(repeated: Mapping[str, Any]) -> str:
    named = "; ".join(
        f"{u['column']} ({u['n_units']} units in {u['n_rows']} rows)" for u in repeated["units"]
    )
    shape = (
        "with a time column, so the table looks longitudinal"
        if repeated.get("time_columns")
        else "so the table is in long or panel format"
    )
    return (
        f"rows repeat one unit: {named}, {shape}; every analysis treats rows as independent, "
        "so intervals may be too narrow; keep one row per unit or read the intervals with care"
    )


def _get(row: Any, key: str) -> Any:
    return row.get(key) if isinstance(row, Mapping) else getattr(row, key, None)


def fitness(
    question_map: Sequence[Mapping[str, Any]],
    source_attributes: Mapping[str, Any],
    plan_requirements: Sequence[Any],
    split: SplitDecision,
    repeated: Mapping[str, Any] | None = None,
) -> tuple[Fitness, list[str], list[str]]:
    """The verdict, one reason per limit, and the ids of the rules that fired.

    A question row carries ``kind`` (population, exposure, outcome, covariate), ``coverage``
    and ``column``. A plan requirement carries the ``column`` it concerns. ``repeated`` lists the
    ``units`` (``column``, ``n_units``, ``n_rows``) whose values repeat and the ``time_columns``;
    a repeat is a limit, never a rejection.
    """
    reasons: list[str] = []
    rules: list[str] = []

    gaps = [
        r for r in question_map if r["kind"] in ("exposure", "outcome") and r["coverage"] == "gap"
    ]
    if gaps:
        rules.append("exposure_or_outcome_gap")
        reasons.append("no column covers the " + " and ".join(sorted({r["kind"] for r in gaps})))
    if split.code == "too_few_rows":
        rules.append("too_few_rows")
        reasons.append(split.reason)
    if rules:
        return Fitness.not_fit, reasons, rules

    for key, value, rule, reason in _ATTRIBUTE_LIMITS:
        if source_attributes.get(key) == value:
            rules.append(rule)
            reasons.append(reason)
    if repeated and repeated.get("units"):
        rules.append("repeated_units")
        reasons.append(_repeat_reason(repeated))
    if any(r["kind"] in ("exposure", "outcome") and r["coverage"] == "proxy" for r in question_map):
        rules.append("proxy")
        reasons.append("a proxy stands for the exposure or outcome")
    if any(r["kind"] == "covariate" and r["coverage"] == "gap" for r in question_map):
        rules.append("covariate_gap")
        reasons.append("a covariate has no column")
    question_columns = {r.get("column") for r in question_map} - {None}
    if any(_get(p, "column") in question_columns for p in plan_requirements):
        rules.append("plan_requirement")
        reasons.append("a question column needs a plan requirement")
    return (Fitness.fit_with_limits if rules else Fitness.fit), reasons, rules
