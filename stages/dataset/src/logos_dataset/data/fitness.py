"""Whether a source fits the question: decided by rules over the question map."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from logos_contract.handoff import Fitness

from logos_dataset.data.recipe import UNCONFIRMED_RULE
from logos_dataset.data.split import SplitDecision

_CLUSTERED = (
    "the linear and logistic regressions cluster their standard errors by the unit, so those "
    "intervals allow for the repeat; the other families treat rows as independent, so their "
    "intervals may be too narrow, and a column that varies within a unit is not modelled as a "
    "change over time; keep one row per unit or read those results with care"
)
_DECLARED_REPEATS = (
    "the source is {}: rows of one unit are not independent; when the table has an id column "
    "that repeats, " + _CLUSTERED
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


#: The statements about the source that a researcher confirms as a whole.
_STATED = ("measurement", "design", "sampling", "represents")


def _repeat_reason(repeated: Mapping[str, Any]) -> str:
    """The note on rows that repeat a unit. It names the number of units and not the filled rows
    of the column: those are the card's counts again, which it may withhold."""
    named = "; ".join(f"{u['column']} ({u['n_units']} units)" for u in repeated["units"])
    shape = (
        "with a time column, so the table looks longitudinal"
        if repeated.get("time_columns")
        else "so the table is in long or panel format"
    )
    return f"rows repeat one unit: {named}, {shape}; {_CLUSTERED}"


_SHOWN = 4  # pairs or columns named in one reason


def _near_copy_reason(anomalies: Sequence[Mapping[str, Any]]) -> str:
    pairs = [f"{a['columns'][0]} and {a['columns'][1]}" for a in anomalies]
    more = f" and {len(pairs) - _SHOWN} more pairs" if len(pairs) > _SHOWN else ""
    return (
        f"these columns move almost together: {'; '.join(pairs[:_SHOWN])}{more}; one may be "
        "derived from the other or recorded after it, so it may be leakage; check how each is made "
        "before you use both"
    )


def _scale_shift_reason(anomalies: Sequence[Mapping[str, Any]]) -> str:
    named = [
        f"{a['columns'][0]} where {a['columns'][1]} is {', '.join(a.get('levels', []))}"
        for a in anomalies
    ]
    more = f" and {len(named) - _SHOWN} more columns" if len(named) > _SHOWN else ""
    return (
        f"a column looks recorded in another unit in some rows: {'; '.join(named[:_SHOWN])}{more}; "
        "a value from those rows is not comparable with the others until the unit is the same"
    )


def _column_reason(anomalies: Sequence[Mapping[str, Any]]) -> str:
    return "; ".join(a["text"] for a in anomalies[:_SHOWN])


def fitness(
    question_map: Sequence[Mapping[str, Any]],
    source_attributes: Mapping[str, Any],
    plan_requirements: Sequence[Mapping[str, Any]],
    split: SplitDecision,
    repeated: Mapping[str, Any] | None = None,
    anomalies: Sequence[Mapping[str, Any]] = (),
) -> tuple[Fitness, list[str], list[str]]:
    """The verdict, one reason per limit, and the ids of the rules that fired.

    A question row carries ``kind`` (population, exposure, outcome, covariate), ``coverage``,
    ``column`` and ``coverage_by``, who answered for the coverage: a model's coverage removes no
    limit. A map with no exposure or no outcome row is not fit, as is one whose exposure or
    outcome is a gap. A plan requirement carries the ``column`` it concerns. ``repeated`` lists the
    ``units`` (``column``, ``n_units``) whose values repeat and the ``time_columns``;
    a repeat is a limit, never a rejection. ``anomalies`` are those code found: a ``near_copy``
    or ``scale_shift`` (``columns``, and for a shift the ``levels``) is a limit too, and so is an
    ``outside_scope``, ``measure_assumed`` or ``unconfirmed_rule`` anomaly of a question column.
    """
    reasons: list[str] = []
    rules: list[str] = []

    gaps = sorted(
        kind
        for kind in ("exposure", "outcome")
        if not (named := [r for r in question_map if r["kind"] == kind])
        or any(r["coverage"] == "gap" for r in named)
    )
    if gaps:
        rules.append("exposure_or_outcome_gap")
        reasons.append("no column covers the " + " and ".join(gaps))
    if split.code == "too_few_rows":
        rules.append("too_few_rows")
        reasons.append(split.reason)
    if rules:
        return Fitness.not_fit, reasons, rules

    for key, value, rule, reason in _ATTRIBUTE_LIMITS:
        if source_attributes.get(key) == value:
            rules.append(rule)
            reasons.append(reason)
    sampling, represents = source_attributes.get("sampling"), source_attributes.get("represents")
    stands_for = represents != "no" and (
        sampling == "census" or (sampling == "probability" and represents == "yes")
    )
    if sampling != "self_selected" and not stands_for:
        rules.append("sample_unknown")
        reasons.append(
            f"it is not shown that the sample stands for the larger set (sampling: "
            f"{sampling or 'not stated'}, represents: {represents or 'not stated'})"
        )
    if not source_attributes.get("confirmed") and any(
        source_attributes.get(key) for key in _STATED
    ):
        rules.append("attributes_unconfirmed")
        reasons.append(
            "how the source was collected and sampled is stated but not confirmed by the "
            "researcher, so no statement about it removes a limit"
        )
    if split.code == "too_few_units":
        rules.append("too_few_units")
        reasons.append(f"{split.reason}; the table is not split, so no part is held back")
    confirming = split.sizes.get("confirmation")
    if confirming is not None and confirming < split.required_n:
        rules.append("underpowered")
        reasons.append(
            f"the rows that confirm are fewer than the {split.required_n} a test of the planned "
            "effect size wants, so a confirmatory test has less power than planned"
        )
    if repeated and repeated.get("units"):
        rules.append("repeated_units")
        reasons.append(_repeat_reason(repeated))
    for kind, reason in (
        ("near_copy", _near_copy_reason),
        ("scale_shift", _scale_shift_reason),
        ("unit_break", _column_reason),
    ):
        if found := [a for a in anomalies if a.get("kind") == kind]:
            rules.append(kind)
            reasons.append(reason(found))
    in_question = {r.get("column") for r in question_map} - {None}
    for kind in ("outside_scope", "measure_assumed", UNCONFIRMED_RULE):
        found = [
            a
            for a in anomalies
            if a.get("kind") == kind and set(a.get("columns", [])) & in_question
        ]
        if found:
            rules.append(kind)
            reasons.append(_column_reason(found))
    if any(r["kind"] in ("exposure", "outcome") and r["coverage"] == "proxy" for r in question_map):
        rules.append("proxy")
        reasons.append("a proxy stands for the exposure or outcome")
    if any(
        r["kind"] in ("exposure", "outcome")
        and r["coverage"] in ("exact", "derived")
        and r.get("coverage_by") != "researcher"
        for r in question_map
    ):
        rules.append("coverage_unconfirmed")
        reasons.append(
            "that these columns measure the exposure and the outcome is the model's reading; the "
            "researcher has not approved the question map"
        )
    if any(r["kind"] == "covariate" and r["coverage"] == "gap" for r in question_map):
        rules.append("covariate_gap")
        reasons.append("a covariate has no column")
    question_columns = {r.get("column") for r in question_map} - {None}
    needing = sorted(
        {str(c) for p in plan_requirements if (c := p.get("column")) in question_columns}
    )
    if needing:
        rules.append("plan_requirement")
        reasons.append(
            f"{'a question column needs' if len(needing) == 1 else 'question columns need'} a "
            f"plan requirement: {', '.join(needing)}"
        )
    return (Fitness.fit_with_limits if rules else Fitness.fit), reasons, rules
