"""Whether a source fits the question: decided by rules over the question map."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from logos_contract.handoff import Fitness

from logos_dataset.data.split import SplitDecision

_ATTRIBUTE_LIMITS = (
    ("measurement", "self_report", "self_report", "self-reported answers"),
    ("design", "cross_section", "cross_section", "one cross-section"),
    ("sampling", "self_selected", "self_selected", "self-selected sample"),
)


def _get(row: Any, key: str) -> Any:
    return row.get(key) if isinstance(row, Mapping) else getattr(row, key, None)


def fitness(
    question_map: Sequence[Mapping[str, Any]],
    source_attributes: Mapping[str, Any],
    plan_requirements: Sequence[Any],
    split: SplitDecision,
) -> tuple[Fitness, list[str], list[str]]:
    """The verdict, one reason per limit, and the ids of the rules that fired.

    A question row carries ``kind`` (population, exposure, outcome, covariate), ``coverage``
    and ``column``. A plan requirement carries the ``column`` it concerns.
    """
    reasons: list[str] = []
    rules: list[str] = []

    gaps = [
        r for r in question_map
        if r["kind"] in ("exposure", "outcome") and r["coverage"] == "gap"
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
