"""How far one exposure and outcome pair of the question map can carry a claim.

Each dimension is read from what code measured: the confirmed time order, the findings of the
screening checks, the data card and the rows complete on the pair. The ceiling follows from the
dimensions alone:

    descriptive  the pair cannot show an association: too little information per parameter, an
                 outcome that does not vary, or an exposure with no contrast
    causal       the time order is confirmed and every dimension of internal validity is ok
    association  every other pair

Generalisation describes who the result speaks for, so it never moves the ceiling, and neither
does what a model states about the source: such a statement can only add a warning. A failing rule
only a model wrote is a finding under its own check id, which no dimension reads."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from logos_contract.handoff_dataset import (
    ClaimCeiling,
    Finding,
    PairDimension,
    PairFitness,
    Timeline,
)
from logos_tables.profiling import is_merged

from logos_dataset.settings import DatasetSettings

#: The checks that say a column may not measure what it is read as. A check of the shape of a
#: column (rounding, zero inflation, sparse levels) is left out: the plan answers it by its model.
_MEASUREMENT_CHECKS = frozenset(
    {"floor_ceiling", "leakage", "near_copy", "scale_shift", "unit_break", "measure_assumed"}
)
#: The measurement checks about a relation between two columns: they touch a pair only when both
#: of its columns are named.
_RELATION_CHECKS = frozenset({"leakage", "near_copy"})
#: The screening checks each dimension reads, in the registry of ``logos_tables.screening``: a
#: check that was skipped, or that has not run, on a column of the pair leaves the dimension
#: unknown, because no finding of it then means nothing was found. ``shapes`` is the reading of the
#: shape of every numeric column that ``floor_ceiling`` builds on; ``near_copy``, ``scale_shift``
#: and ``unit_break`` are anomalies of the table that the prelude marks when the answer that finds
#: them was withheld, and ``measure_assumed`` is no check that can be skipped.
#:
#:     measurement  floor_ceiling, shapes, leakage, near_copy, scale_shift, unit_break
#:     missing      value_completeness, missing_model, little_mcar
#:     positivity   positivity
#:     cluster      cluster_icc
#:
#: timing, sample_strength and generalisation read no screening check.
_MEASUREMENT_SCREENS = (
    "floor_ceiling",
    "shapes",
    "leakage",
    "near_copy",
    "scale_shift",
    "unit_break",
)
_MISSING_SCREENS = ("value_completeness", "missing_model", "little_mcar")
#: The name under which a skipped entry with no columns says that the whole screening did not run.
_WHOLE_SCREENING = "screening"
#: A skip that is the ordinary answer of a table the check has nothing to judge on: Little's test
#: with no missing pattern among the columns says that nothing is missing there.
_NOTHING_TO_JUDGE = frozenset({("little_mcar", "no_missing_pattern")})
_NUMERIC = ("scale", "count")
_LONGITUDINAL_DESIGNS = ("panel", "repeated_cross_section")


@dataclass(frozen=True)
class PairFacts:
    """What the dimensions read. ``variables`` are the entries of the data card by name;
    ``complete`` holds, per pair, the rows complete on the exposure, the outcome and the covariates
    of the question map; ``repeated`` lists the columns that repeat a unit. ``skipped_checks`` lists
    the screening checks that could not judge some columns (``check_id``, ``columns``, ``reason``;
    no columns means the whole check, and the check_id ``screening`` with no columns means the whole
    screening), and is None until the screening has run."""

    question_map: Sequence[Mapping[str, Any]]
    variables: Mapping[str, Mapping[str, Any]]
    complete: Mapping[tuple[str, str], int]
    n_rows: int | None
    confirmation_share: float
    findings: Sequence[Finding]
    timeline: Timeline | None
    attributes: Mapping[str, Any]
    repeated: Sequence[Mapping[str, Any]]
    time_columns: Sequence[str]
    analysis_unit: str | None
    skipped_checks: Sequence[Mapping[str, Any]] | None


def _not_judged(
    check_ids: Sequence[str], exposure: str, outcome: str, facts: PairFacts
) -> str | None:
    """Why the checks of a dimension say nothing about the pair, or None when each looked at it. No
    finding means that nothing was found only when the check ran. An entry of ``skipped_checks``
    with no columns means the whole check did not run; one named ``screening`` with no columns means
    no check of the screening did."""
    names = ", ".join(check_ids)
    if facts.skipped_checks is None:
        return f"the screening has not run, so check {names} did not look at this pair"
    for skipped in facts.skipped_checks:
        columns = set(skipped.get("columns") or [])
        check_id, reason = skipped["check_id"], skipped.get("reason", "skipped")
        if check_id == _WHOLE_SCREENING and not columns:
            return (
                f"the screening could not run: {reason}, so check {names} did not look at this pair"
            )
        if check_id in check_ids and (not columns or columns & {exposure, outcome}):
            if (check_id, reason) in _NOTHING_TO_JUDGE:
                continue
            return f"check {check_id} could not judge this pair: {reason}"
    return None


def _columns(question_map: Sequence[Mapping[str, Any]], kind: str) -> list[str]:
    return list(
        dict.fromkeys(r["column"] for r in question_map if r["kind"] == kind and r["column"])
    )


def pairs_of(question_map: Sequence[Mapping[str, Any]]) -> list[tuple[str, str]]:
    """Every exposure and outcome pair the question map names."""
    return [
        (exposure, outcome)
        for exposure in _columns(question_map, "exposure")
        for outcome in _columns(question_map, "outcome")
        if exposure != outcome
    ]


def covariates_of(
    question_map: Sequence[Mapping[str, Any]], exposure: str, outcome: str
) -> list[str]:
    return [c for c in _columns(question_map, "covariate") if c not in (exposure, outcome)]


def _summary(variable: Mapping[str, Any]) -> Mapping[str, Any]:
    return variable.get("summary") or {}


def _level_counts(variable: Mapping[str, Any]) -> list[int]:
    """The rows of each listed level, in file or scale order; a count the card hides is 0."""
    return [
        entry.get("count") or 0
        for entry in variable.get("values") or []
        if not entry.get("missing") and not is_merged(entry["value"])
    ]


def _two_levels(variable: Mapping[str, Any]) -> bool:
    return _summary(variable).get("n_distinct") == 2


def _informative(variable: Mapping[str, Any]) -> tuple[int, str] | None:
    """How many filled rows of the outcome inform a coefficient, and what they are called; None
    when the card does not list the levels that decide it.

    A number counts its rows. Two levels or nominal levels count the rarest level, the events of
    the weakest contrast. Ordered levels count the smaller side of the most balanced cut, because
    a proportional odds model uses every cut and so knows at least what that one cut knows."""
    measure = variable["measure"]
    distinct = _summary(variable).get("n_distinct")
    if distinct is not None and distinct < 2:
        return 0, "events"
    if measure in _NUMERIC and not _two_levels(variable):
        return int(_summary(variable).get("n_valid") or 0), "complete rows"
    counts = _level_counts(variable)
    if len(counts) < 2:
        return None
    if measure != "ordinal":
        return min(counts), "events"
    total, below, best = sum(counts), 0, 0
    for count in counts[:-1]:
        below += count
        best = max(best, min(below, total - below))
    return best, "events"


def _parameters(columns: Sequence[str], variables: Mapping[str, Mapping[str, Any]]) -> int:
    """One per number or ordered column, one less than the levels of a nominal column."""
    total = 0
    for column in columns:
        variable = variables.get(column)
        nominal = variable is not None and variable["measure"] == "nominal"
        levels = (_summary(variable).get("n_distinct") or 2) if nominal and variable else 2
        total += max(levels - 1, 1)
    return total


def _strength(
    exposure: str, outcome: str, facts: PairFacts, limits: DatasetSettings
) -> tuple[PairDimension, bool]:
    """The information per parameter in the confirming part, and whether it is under the floor."""
    complete = facts.complete.get((exposure, outcome))
    variable = facts.variables.get(outcome)
    informative = None if variable is None else _informative(variable)
    if complete is None or variable is None or informative is None:
        missing = PairDimension(
            status="unknown", reason=f"no count of the information about {outcome} is recorded"
        )
        return missing, False
    filled, word = informative
    valid = int(_summary(variable).get("n_valid") or 0)
    count = filled * complete / valid * facts.confirmation_share if valid else 0.0
    parameters = _parameters(
        [exposure, *covariates_of(facts.question_map, exposure, outcome)], facts.variables
    )
    per_parameter = count / parameters
    said = (
        f"{per_parameter:.1f}"
        if count >= limits.min_cell
        else f"under {limits.min_cell / parameters:.1f}"
    )
    text = (
        f"{said} {word} per parameter of {exposure} and its covariates in the rows that confirm "
        f"(about {parameters} parameters)"
    )
    if per_parameter < limits.pair_strength_per_parameter:
        reason = f"{text}; at least {limits.pair_strength_per_parameter:g} are wanted"
        return PairDimension(status="limited", reason=reason), (
            per_parameter < limits.pair_floor_per_parameter
        )
    return PairDimension(status="ok", reason=text), False


def _touches(finding: Finding, exposure: str, outcome: str) -> bool:
    named = set(finding.columns)
    if finding.check_id in _RELATION_CHECKS:
        return {exposure, outcome} <= named
    return bool({exposure, outcome} & named)


def _measurement(exposure: str, outcome: str, facts: PairFacts) -> PairDimension:
    reasons = [
        f"{r['column']} is a proxy for what the question asks"
        for r in facts.question_map
        if r["column"] in (exposure, outcome) and r["coverage"] == "proxy"
    ]
    reasons += [
        f"check {f.check_id} reports a problem with {', '.join(f.columns)}"
        for f in facts.findings
        if f.check_id in _MEASUREMENT_CHECKS and _touches(f, exposure, outcome)
    ]
    if reasons:
        return PairDimension(status="limited", reason="; ".join(reasons))
    if blind := _not_judged(_MEASUREMENT_SCREENS, exposure, outcome, facts):
        return PairDimension(status="unknown", reason=blind)
    return PairDimension(status="ok")


def _timing(exposure: str, outcome: str, timeline: Timeline | None) -> PairDimension:
    if timeline is None:
        return PairDimension(status="unknown", reason="no time order of the columns is recorded")
    if timeline.precedes(exposure, outcome):
        return PairDimension(status="ok", reason=f"{exposure} is confirmed before {outcome}")
    if timeline.precedes(outcome, exposure):
        return PairDimension(status="limited", reason=f"{outcome} is confirmed before {exposure}")
    unsettled = [
        column
        for column in (exposure, outcome)
        if (claim := timeline.columns.get(column)) is None or claim.status != "confirmed"
    ]
    if unsettled:
        reason = f"the time of {' and '.join(unsettled)} is not confirmed"
        return PairDimension(status="unknown", reason=reason)
    reason = f"{exposure} and {outcome} are confirmed in one tier, so their order is not settled"
    return PairDimension(status="limited", reason=reason)


def _missing(
    exposure: str, outcome: str, facts: PairFacts, limits: DatasetSettings
) -> PairDimension:
    complete = facts.complete.get((exposure, outcome))
    if complete is None or not facts.n_rows:
        return PairDimension(status="unknown", reason="no count of complete rows is recorded")
    lost = facts.n_rows - complete
    said = (
        f"fewer than {limits.min_cell} of {facts.n_rows}"
        if 0 < lost < limits.min_cell
        else f"{lost} of {facts.n_rows}"
    )
    text = f"{said} rows are not complete on the pair and its covariates"
    if lost / facts.n_rows >= limits.pair_missing_share_max:
        return PairDimension(status="limited", reason=text)
    explained = [
        f.columns[0]
        for f in facts.findings
        if f.check_id == "missing_model" and f.columns and f.columns[0] in (exposure, outcome)
    ]
    if explained:
        reason = f"{text}; other columns predict where {', '.join(explained)} is empty"
        return PairDimension(status="limited", reason=reason)
    if blind := _not_judged(_MISSING_SCREENS, exposure, outcome, facts):
        return PairDimension(status="unknown", reason=f"{text}; {blind}")
    return PairDimension(status="ok", reason=text if lost else "")


def _no_contrast(variable: Mapping[str, Any] | None, min_cell: int) -> bool:
    """Whether a column holds one value only, or one level with rows enough to be compared."""
    if variable is None:
        return False
    distinct = _summary(variable).get("n_distinct")
    if distinct is not None and distinct < 2:
        return True
    if variable["measure"] in _NUMERIC:
        return False
    counts = _level_counts(variable)
    return bool(counts) and sum(c >= min_cell for c in counts) < 2


def _positivity(exposure: str, outcome: str, facts: PairFacts, min_cell: int) -> PairDimension:
    if _no_contrast(facts.variables.get(exposure), min_cell):
        return PairDimension(status="limited", reason=f"{exposure} has no contrast to compare")
    if any(f.check_id == "positivity" and f.columns[:1] == [exposure] for f in facts.findings):
        reason = f"for some rows the chance of a level of {exposure} is far from its overall share"
        return PairDimension(status="limited", reason=reason)
    if reason := _not_judged(("positivity",), exposure, outcome, facts):
        return PairDimension(status="unknown", reason=reason)
    if not covariates_of(facts.question_map, exposure, outcome):
        reason = f"the question map names no covariate to check {exposure} against"
        return PairDimension(status="unknown", reason=reason)
    return PairDimension(status="ok")


def _clusters_errors(exposure: str, outcome: str, facts: PairFacts) -> bool:
    """Whether a regression that clusters its standard errors fits the pair: only the linear and
    logistic regressions do, which need a number or two levels on both sides."""
    y, x = facts.variables.get(outcome), facts.variables.get(exposure)
    if y is None or x is None:
        return False
    many_levels = x["measure"] == "nominal" and not _two_levels(x)
    return (y["measure"] in _NUMERIC or _two_levels(y)) and not many_levels


def _cluster(
    exposure: str, outcome: str, facts: PairFacts, limits: DatasetSettings
) -> PairDimension:
    units = [
        u["column"]
        for u in facts.repeated
        if not u.get("found") or int(u["n_units"]) >= limits.split_min_units
    ]
    groups = sorted(
        {
            f.columns[0]
            for f in facts.findings
            if f.check_id == "cluster_icc" and {exposure, outcome} & set(f.columns[1:])
        }
        - set(units)
    )
    if groups:
        reason = f"rows within {', '.join(groups)} resemble each other and nothing clusters by it"
        return PairDimension(status="limited", reason=reason)
    blind = _not_judged(("cluster_icc",), exposure, outcome, facts)
    if not units:
        return (
            PairDimension(status="unknown", reason=blind) if blind else PairDimension(status="ok")
        )
    if facts.analysis_unit is None:
        reason = f"rows repeat a unit ({', '.join(units)}) with too few units to cluster by"
        return PairDimension(status="limited", reason=reason)
    if not _clusters_errors(exposure, outcome, facts):
        reason = f"rows repeat {facts.analysis_unit} and no family for this pair clusters by it"
        return PairDimension(status="limited", reason=reason)
    if blind:
        return PairDimension(status="unknown", reason=blind)
    return PairDimension(
        status="ok", reason=f"a linear or logistic regression clusters by {facts.analysis_unit}"
    )


def _generalisation(facts: PairFacts) -> PairDimension:
    attributes = facts.attributes
    if not attributes:
        return PairDimension(status="unknown", reason="the source attributes are not stated")
    limits: list[str] = []
    if attributes.get("design") in _LONGITUDINAL_DESIGNS or (facts.time_columns and facts.repeated):
        limits.append(
            "the rows follow units over time: this stage is proven on cross-sections only"
        )
    sampling, represents = attributes.get("sampling"), attributes.get("represents")
    if sampling == "self_selected" or represents == "no":
        limits.append(f"the sample ({sampling}) does not stand for the larger set")
    if limits:
        return PairDimension(status="limited", reason="; ".join(limits))
    if sampling == "census" or (sampling == "probability" and represents == "yes"):
        return PairDimension(status="ok")
    reason = "it is not known whether the sample stands for the larger set"
    return PairDimension(status="unknown", reason=reason)


def _ceiling(internal: Sequence[PairDimension], cannot_associate: bool) -> ClaimCeiling:
    if cannot_associate:
        return "descriptive"
    return "causal" if all(d.status == "ok" for d in internal) else "association"


def pair_fitness(facts: PairFacts, limits: DatasetSettings) -> list[PairFitness]:
    """One entry per exposure and outcome pair of the question map."""
    found = []
    for exposure, outcome in pairs_of(facts.question_map):
        strength, under_floor = _strength(exposure, outcome, facts, limits)
        timing = _timing(exposure, outcome, facts.timeline)
        measurement = _measurement(exposure, outcome, facts)
        missing = _missing(exposure, outcome, facts, limits)
        positivity = _positivity(exposure, outcome, facts, limits.min_cell)
        cluster = _cluster(exposure, outcome, facts, limits)
        found.append(
            PairFitness(
                exposure=exposure,
                outcome=outcome,
                timing=timing,
                measurement=measurement,
                sample_strength=strength,
                missing=missing,
                positivity=positivity,
                cluster=cluster,
                generalisation=_generalisation(facts),
                claim_ceiling=_ceiling(
                    (timing, measurement, strength, missing, positivity, cluster),
                    under_floor or _no_contrast(facts.variables.get(exposure), limits.min_cell),
                ),
            )
        )
    return found
