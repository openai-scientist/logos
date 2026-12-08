"""Whether a source fits the question: decided by rules over the question map."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from logos_contract.handoff import Fitness
from logos_contract.handoff_dataset import DataLimit

from logos_dataset.data.pair_fitness import NON_PROBABILITY, named_columns, no_covariate_reason
from logos_dataset.data.recipe import UNCONFIRMED_RULE
from logos_dataset.data.split import SplitDecision

_CLUSTERED = (
    "the linear and logistic regressions cluster their standard errors by the unit, so those "
    "intervals allow for the repeat; the other families treat rows as independent, so their "
    "intervals may be too narrow, and a column that varies within a unit is not modelled as a "
    "change over time; keep one row per unit or read those results with care"
)
#: The note when no column has the units a cluster-robust error needs: no analysis clusters.
_UNCLUSTERED = (
    "no column has enough units for a cluster-robust error, so every method treats the rows as "
    "independent and its intervals may be too narrow; read those results with care"
)
_DECLARED_REPEATS = (
    "the source is {}: rows of one unit are not independent; when the table has an id column "
    "that repeats, " + _CLUSTERED
)
_ATTRIBUTE_LIMITS = (
    ("measurement", "self_report", "self_report", "self-reported answers"),
    ("design", "cross_section", "cross_section", "one cross-section"),
    ("sampling", "self_selected", "self_selected", "self-selected sample"),
    ("sampling", "convenience", "convenience_sample", "convenience sample"),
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
    units = repeated["units"]
    if all(u.get("found") for u in units):
        # a column found from the data, not named like an id: its rows are different units that
        # share its value, as people of one year share that year's figures, not one unit again
        # commas, not semicolons: a semicolon already parts the clauses of this reason
        named = ", ".join(f"{u['column']} ({u['n_units']} groups)" for u in units)
        lead = (
            f"rows fall into groups by {named}: the rows of one group share those values and may "
            "not be independent"
        )
    else:
        named = "; ".join(f"{u['column']} ({u['n_units']} units)" for u in units)
        shape = (
            "with a time column, so the table looks longitudinal"
            if repeated.get("time_columns")
            else "so the table is in long or panel format"
        )
        lead = f"rows repeat one unit: {named}, {shape}"
    # the analyses cluster only by the column with enough units (``analysis_unit``); a caller that
    # does not say which keeps the note on clustering
    clustered = repeated.get("cluster", True)
    return f"{lead}; {_CLUSTERED if clustered else _UNCLUSTERED}"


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


def self_reported(
    question_map: Sequence[Mapping[str, Any]], attributes: Mapping[str, Any]
) -> list[str] | None:
    """The exposure and outcome columns whose own measurement group says self-report; a column in
    no group takes the table-level word. None when the source states no groups: the table-level
    word then stands for every column."""
    groups = attributes.get("measurement_groups") or []
    if not groups:
        return None
    by_column = {c: g["measurement"] for g in groups for c in g["columns"]}
    table = attributes.get("measurement")
    columns = sorted(
        {
            str(r["column"])
            for r in question_map
            if r["kind"] in ("exposure", "outcome") and r.get("column")
        }
    )
    return [c for c in columns if by_column.get(c, table) == "self_report"]


def limit_records(
    rules: Sequence[str],
    reasons: Sequence[str],
    question_map: Sequence[Mapping[str, Any]],
    attributes: Mapping[str, Any],
    pairs: Sequence[Any] = (),
    arms: Sequence[int] | None = None,
    plan_requirements: Sequence[Mapping[str, Any]] = (),
) -> list[DataLimit]:
    """The limits a later record can settle, from the rules that fired (``rules`` and ``reasons``
    run in step) and the pairs whose positivity waits for the covariates of a plan. A requirement
    recorded on a column of the question is settled by the programs that place its levels. The
    other limits stay text in ``table_limits``."""
    found: list[DataLimit] = []
    for rule, text in zip(rules, reasons, strict=True):
        if rule == "self_report":
            columns = self_reported(question_map, attributes) or []
            found.append(
                DataLimit(
                    rule=rule,
                    kind="measurement",
                    subject=",".join(columns) or "table",
                    text=text,
                    settled_by="measurement",
                )
            )
        elif rule == "underpowered":
            found.append(
                DataLimit(
                    rule=rule,
                    kind="allocation",
                    subject="allocation",
                    text=text,
                    settled_by="split.allocation",
                    arms=None if arms is None else [int(a) for a in arms],
                )
            )
        elif rule == "plan_requirement":
            question_columns = {r.get("column") for r in question_map} - {None}
            columns = sorted(
                {str(c) for p in plan_requirements if (c := p.get("column")) in question_columns}
            )
            found.append(
                DataLimit(
                    rule=rule,
                    kind="plan_requirement",
                    subject=",".join(columns),
                    text=text,
                    settled_by="plan.programs",
                )
            )
    found += [
        DataLimit(
            rule="positivity_no_covariate",
            kind="covariates",
            subject=f"{p.exposure}/{p.outcome}",
            text=p.positivity.reason,
            settled_by="plan.covariates",
        )
        for p in pairs
        if p.positivity.reason == no_covariate_reason(p.exposure)
    ]
    return found


def _by_role(question_map: Sequence[Mapping[str, Any]], chosen: Any) -> str:
    """Which columns measure the exposure and the outcome among the rows ``chosen`` keeps, as
    "RemoteWork and WorkExp measure the exposure, and JobSat measures the outcome"; empty for
    none."""
    parts = []
    for role in ("exposure", "outcome"):
        columns = sorted(
            {
                str(r["column"])
                for r in question_map
                if r["kind"] == role and r.get("column") and chosen(r)
            }
        )
        if columns:
            verb = "measures" if len(columns) == 1 else "measure"
            parts.append(f"{' and '.join(columns)} {verb} the {role}")
    return ", and ".join(parts)


#: Exploration rows serve no confirmatory question, so a table without them is no less fit for one.
_STATED_ONLY = frozenset({"no_exploration_rows"})
#: Limits every question on this source carries: a reader finds those of the question first.
_OF_THE_DESIGN = frozenset(
    {
        *(rule for _, _, rule, _ in _ATTRIBUTE_LIMITS),
        "sample_unknown",
        "sampling_unconfirmed",
        "measurement_unconfirmed",
        "attributes_unconfirmed",
    }
)


def fitness(
    question_map: Sequence[Mapping[str, Any]],
    source_attributes: Mapping[str, Any],
    plan_requirements: Sequence[Mapping[str, Any]],
    split: SplitDecision,
    repeated: Mapping[str, Any] | None = None,
    anomalies: Sequence[Mapping[str, Any]] = (),
    wide_failures: Sequence[Mapping[str, Any]] = (),
    incomplete: str | None = None,
    outcome_floors: Sequence[str] = (),
) -> tuple[Fitness, list[str], list[str]]:
    """The verdict, one reason per limit, and the ids of the rules that fired. The limits of this
    question come first and those of the design of the source after them.

    A question row carries ``kind`` (population, exposure, outcome, covariate), ``coverage``,
    ``column`` and ``coverage_by``, who answered for the coverage: a model's coverage removes no
    limit. A map with no exposure or no outcome row is not fit, as is one whose exposure or
    outcome is a gap the researcher approved; a gap only a model named is a limit
    (``gap_unconfirmed``). A sampling or measurement that would lift a limit counts only once the
    researcher confirmed the statements: until then it is a limit of its own. A plan requirement
    carries the ``column`` it concerns. ``repeated`` lists the ``units`` (``column``, ``n_units``)
    whose values repeat and the ``time_columns``; a repeat is a limit, never a rejection.
    ``anomalies`` are those code found: a ``near_copy``,
    ``scale_shift`` (``columns``, and for a shift the ``levels``), ``unit_break``,
    ``outside_scope``, ``measure_assumed`` or ``unconfirmed_rule`` anomaly that touches a question
    column is a limit too; one of other columns stays a finding and says nothing of this question.
    ``wide_failures`` are the checks that fail on many rows (``columns``, ``text``); one on a
    question column is a limit. ``outcome_floors`` are the limits of outcomes whose 0s may stand
    for a measure never taken, each already a sentence. ``incomplete`` is the reason when most
    rows are not complete on the question's columns. A rule in ``_STATED_ONLY`` is stated with its
    reason and leaves the verdict as it was. A population row says who the question is about:
    while the researcher has not confirmed it (``coverage_by``) the verdict carries
    ``population_unconfirmed``, and a population no column covers carries ``population_gap``, and a
    proxy population with no level chosen, which keeps every row, carries
    ``population_not_narrowed``. A map with no population row states nothing about it.
    """
    reasons: list[str] = []
    rules: list[str] = []

    gaps, stated_gaps = [], []
    for kind in ("exposure", "outcome"):
        named = [r for r in question_map if r["kind"] == kind]
        if not named:
            gaps.append(kind)
        elif any(r["coverage"] == "gap" for r in named):
            # a gap only a model named is not the researcher's: it limits and rejects nothing
            stated = all(
                r.get("coverage_by") != "researcher" for r in named if r["coverage"] == "gap"
            )
            (stated_gaps if stated else gaps).append(kind)
    if gaps:
        rules.append("exposure_or_outcome_gap")
        reasons.append("no column covers the " + " and ".join(gaps))
    if split.code == "too_few_to_show":
        rules.append("too_few_to_show")
        reasons.append(split.reason)
    if rules:
        return Fitness.not_fit, reasons, rules

    if split.code == "too_few_rows":
        # a small table is analysed whole: its size is a limit the plan states, not a rejection
        rules.append("too_few_rows")
        reasons.append(split.reason)
    if incomplete:
        rules.append("most_rows_incomplete")
        reasons.append(incomplete)
    for key, value, rule, reason in _ATTRIBUTE_LIMITS:
        if source_attributes.get(key) == value:
            reported = self_reported(question_map, source_attributes)
            if rule == "self_report" and reported:
                reason = f"self-reported answers ({', '.join(reported)})"
            elif rule == "self_report" and reported is not None:
                # every column of the question was made another way: the table-level word is not
                # a limit of this question
                continue
            rules.append(rule)
            reasons.append(reason)
    sampling, represents = source_attributes.get("sampling"), source_attributes.get("represents")
    stands_for = represents != "no" and (
        sampling == "census" or (sampling == "probability" and represents == "yes")
    )
    confirmed = bool(source_attributes.get("confirmed"))
    if stands_for and not confirmed:
        rules.append("sampling_unconfirmed")
        reasons.append(
            f"the sample is stated as {sampling}, which would lift the limit on the larger set, "
            "but the researcher has not confirmed it, so the limit stays"
        )
    if source_attributes.get("measurement") == "instrument" and not confirmed:
        rules.append("measurement_unconfirmed")
        reasons.append(
            "the answers are stated as measured by an instrument, which would lift the limit of "
            "self-reported answers, but the researcher has not confirmed it, so the limit stays"
        )
    if sampling not in NON_PROBABILITY and not stands_for:
        rules.append("sample_unknown")
        reasons.append(
            f"it is not shown that the sample stands for the larger set (sampling: "
            f"{sampling or 'not stated'}, represents: {represents or 'not stated'})"
        )
    if not confirmed and any(source_attributes.get(key) for key in _STATED):
        rules.append("attributes_unconfirmed")
        reasons.append(
            "how the source was collected and sampled is stated but not confirmed by the "
            "researcher, so a statement that would lift a limit does not"
        )
    if split.code == "too_few_units":
        rules.append("too_few_units")
        reasons.append(f"{split.reason}; the table is not split, so no part is held back")
    if split.code == "no_exploration":
        rules.append("no_exploration_rows")
        reasons.append(split.reason)
    confirming = split.sizes.get("confirmation")
    if confirming is not None and confirming < split.required_n:
        rules.append("underpowered")
        reasons.append(
            f"the rows kept for checking your claim are fewer than the {split.required_n} that "
            "the comparison needs, at the sizes of its groups, to find a small difference (0.2 "
            "standard deviations, the default), so it may miss a real difference of that size"
        )
        if split.mde is not None:
            # a line of its own: a reader who sees the sentence above cut short still finds it
            rules.append("underpowered_mde")
            reasons.append(
                f"the smallest difference those rows detect is {split.mde:.2f} standard "
                "deviations (approximate, before the method is chosen)"
            )
    if repeated and repeated.get("units"):
        rules.append("repeated_units")
        reasons.append(_repeat_reason(repeated))
    in_question = {r.get("column") for r in question_map} - {None}
    of_question = [
        a
        for a in anomalies
        if set(named_columns(a.get("kind", ""), a.get("columns", []))) & in_question
    ]
    for kind, reason in (
        ("near_copy", _near_copy_reason),
        ("scale_shift", _scale_shift_reason),
        ("unit_break", _column_reason),
        ("mixed_unit", _column_reason),
        ("outside_scope", _column_reason),
        ("measure_assumed", _column_reason),
        (UNCONFIRMED_RULE, _column_reason),
    ):
        if found := [a for a in of_question if a.get("kind") == kind]:
            rules.append(kind)
            reasons.append(reason(found))
    if outcome_floors:
        rules.append("outcome_floor")
        reasons.append("; ".join(outcome_floors[:_SHOWN]))
    if found := [w for w in wide_failures if set(w["columns"]) & in_question]:
        rules.append("check_fails_widely")
        reasons.append(_column_reason(found))
    if stated_gaps:
        rules.append("gap_unconfirmed")
        reasons.append(
            f"the assistant reports that no column covers the {' and '.join(stated_gaps)}; you "
            "have not confirmed this, so the table is not rejected for it"
        )
    if proxies := _by_role(question_map, lambda r: r["coverage"] == "proxy"):
        rules.append("proxy")
        reasons.append(f"{proxies} only approximately")
    if read := _by_role(
        question_map,
        lambda r: r["coverage"] in ("exact", "derived") and r.get("coverage_by") != "researcher",
    ):
        rules.append("coverage_unconfirmed")
        reasons.append(f"the assistant read that {read}; you have not confirmed this yet")
    populations = [r for r in question_map if r["kind"] == "population"]
    if any(r["coverage"] == "gap" for r in populations):
        rules.append("population_gap")
        reasons.append(
            "no column says who the question is about, so the result speaks for the whole table"
        )
    if unnarrowed := sorted(
        {
            str(r.get("column"))
            for r in populations
            if r["coverage"] == "proxy" and not r.get("levels")
        }
    ):
        rules.append("population_not_narrowed")
        reasons.append(
            f"{', '.join(unnarrowed)} only approximates who the question is about and no level of "
            "it is chosen, so the result speaks for every row of the table"
        )
    if unconfirmed := sorted(
        {
            str(r.get("column"))
            for r in populations
            if r["coverage"] in ("exact", "derived") and r.get("coverage_by") != "researcher"
        }
    ):
        rules.append("population_unconfirmed")
        reasons.append(
            f"who the question is about is the assistant's reading of {', '.join(unconfirmed)}; "
            "you have not confirmed it, so it narrows no claim yet"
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
        # the requirement itself, so the limit says what the plan must do, not only where
        said = sorted(
            {
                str(p["what"]).strip().rstrip(".")
                for p in plan_requirements
                if p.get("column") in needing and str(p.get("what") or "").strip()
            }
        )
        reasons.append(
            "the analysis plan must follow "
            f"{'a requirement' if len(needing) == 1 else 'requirements'} recorded on "
            f"{', '.join(needing)}" + (f": {'; '.join(said)}" if said else "")
        )
    lowering = [rule for rule in rules if rule not in _STATED_ONLY]
    # the smallest difference the confirming rows detect is the number a reader needs first, so it
    # leads the limits of the question and never falls into "and N more"
    ranked = sorted(
        zip(rules, reasons, strict=True),
        key=lambda limit: (limit[0] in _OF_THE_DESIGN, limit[0] != "underpowered_mde"),
    )
    return (
        Fitness.fit_with_limits if lowering else Fitness.fit,
        [reason for _, reason in ranked],
        [rule for rule, _ in ranked],
    )
