"""How far one exposure and outcome pair of the question map can carry a claim.

Each dimension is read from what code measured: the findings of the screening checks, the data card
and the rows complete on the pair. The ceiling follows from the dimensions alone:

    descriptive  the pair cannot show an association: too little information per parameter or
                 no count of it, an outcome that does not vary, or an exposure with no contrast
    association  every other pair

This stage never publishes a causal ceiling: the researcher is asked the time order only after there
are hypotheses, so the timing of a pair stays unknown here and a later stage opens a causal claim.

Generalisation describes who the result speaks for, so it never moves the ceiling, and neither
does what a model states about the source: such a statement can only add a warning, and gives no
ok until the researcher confirms it. A failing rule only a model wrote is a finding under its own
check id, which no dimension reads."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from logos_contract.handoff_dataset import (
    ASSOCIATION,
    DESCRIPTIVE,
    FLOOR_CEILING,
    MEASURE_ASSUMED,
    NEAR_COPY,
    SCALE_SHIFT,
    UNIT_BREAK,
    Finding,
    PairDimension,
    PairFitness,
)

from logos_dataset.settings import DatasetSettings

#: The checks that say a column may not measure what it is read as. A check of the shape of a
#: column (rounding, zero inflation, sparse levels) is left out: the plan answers it by its model.
_MEASUREMENT_CHECKS = frozenset(
    {FLOOR_CEILING, "leakage", NEAR_COPY, SCALE_SHIFT, UNIT_BREAK, MEASURE_ASSUMED}
)
#: The measurement checks about a relation between two columns: they touch a pair only when both
#: of its columns are named.
_RELATION_CHECKS = frozenset({"leakage", NEAR_COPY})
#: The measurement anomalies that name the mismeasured column first and then the column that
#: groups or orders the rows: only the first may be mismeasured.
_FIRST_COLUMN_CHECKS = frozenset({SCALE_SHIFT, UNIT_BREAK})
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
    FLOOR_CEILING,
    "shapes",
    "leakage",
    NEAR_COPY,
    SCALE_SHIFT,
    UNIT_BREAK,
)
_MISSING_SCREENS = ("value_completeness", "missing_model", "little_mcar")
#: The name under which a skipped entry with no columns says that the whole screening did not run.
_WHOLE_SCREENING = "screening"
#: A skip that leaves the column judged: Little's test with no missing pattern among the columns
#: says that nothing is missing there, a column Little's test cannot read (text, an outcome) is
#: still judged by the model of its empty cells, whose own skip counts, and a column past the limit
#: of predictors of the missing model is still tested as a column with missing cells.
_NOTHING_TO_JUDGE = frozenset(
    {
        ("little_mcar", "no_missing_pattern"),
        ("little_mcar", "not_read"),
        ("missing_model", "too_many_columns"),
    }
)
#: The check whose skip names an outcome and the columns not measured against it: it leaves a pair
#: unjudged only when it names both columns of the pair.
_PAIR_SKIPS = frozenset({"leakage"})
_NUMERIC = ("scale", "count")
_LONGITUDINAL_DESIGNS = ("panel", "repeated_cross_section")


@dataclass(frozen=True)
class PairFacts:
    """What the dimensions read. ``variables`` are the entries by name of the data card of the
    cleaned table, so their counts share one base with ``complete`` and ``level_counts``;
    ``complete`` holds, per pair, the rows complete on the exposure, the outcome and the covariates
    of the question map; ``level_counts`` holds, per column, the rows of each level of the cleaned
    table in the order of the values, a level under the minimum cell as None, and has no entry for
    a column not counted; ``confirmation_share`` is the share of rows that confirm, None before a
    split is drawn; ``repeated`` lists the columns that repeat a unit. ``skipped_checks`` lists the
    screening checks that could not judge some columns (``check_id``, ``columns``, ``reason``; no
    columns means the whole check, and the check_id ``screening`` with no columns means the whole
    screening), and is None until the screening has run."""

    question_map: Sequence[Mapping[str, Any]]
    variables: Mapping[str, Mapping[str, Any]]
    complete: Mapping[tuple[str, str], int]
    level_counts: Mapping[str, Sequence[int | None]]
    n_rows: int | None
    confirmation_share: float | None
    findings: Sequence[Finding]
    attributes: Mapping[str, Any]
    repeated: Sequence[Mapping[str, Any]]
    time_columns: Sequence[str]
    analysis_unit: str | None
    skipped_checks: Sequence[Mapping[str, Any]] | None


def _skip_reaches(check_id: str, columns: set[str], read: set[str]) -> bool:
    if not columns:
        return True
    return read <= columns if check_id in _PAIR_SKIPS else bool(columns & read)


def _not_judged(
    check_ids: Sequence[str], columns_read: Sequence[str], facts: PairFacts
) -> str | None:
    """Why the checks of a dimension say nothing about the pair, or None when each looked at it. No
    finding means that nothing was found only when the check ran. ``columns_read`` are the columns
    of the pair whose skip matters to the dimension. An entry of ``skipped_checks`` with no columns
    means the whole check did not run; one named ``screening`` with no columns means no check of the
    screening did."""
    names, read = ", ".join(check_ids), set(columns_read)
    if facts.skipped_checks is None:
        return f"the screening has not run, so check {names} did not look at this pair"
    for skipped in facts.skipped_checks:
        columns = set(skipped.get("columns") or [])
        check_id, reason = skipped["check_id"], skipped.get("reason", "skipped")
        if check_id == _WHOLE_SCREENING and not columns:
            return (
                f"the screening could not run: {reason}, so check {names} did not look at this pair"
            )
        if check_id in check_ids and _skip_reaches(check_id, columns, read):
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


def _measure(variable: Mapping[str, Any]) -> str:
    """The measure the dimensions count with. A model may only turn nominal text into ordered
    levels, and until someone confirms it the levels are counted as the profile read them."""
    return "nominal" if variable.get("measure_source") == "llm" else variable["measure"]


def _two_levels(variable: Mapping[str, Any]) -> bool:
    return _summary(variable).get("n_distinct") == 2


def reads_levels(variable: Mapping[str, Any] | None) -> bool:
    """Whether the fitness of a pair reads the rows per level of this column. A number with more
    than two values counts its rows instead."""
    return variable is not None and (variable["measure"] not in _NUMERIC or _two_levels(variable))


def _informative(
    variable: Mapping[str, Any], counts: Sequence[int | None] | None
) -> tuple[int, str] | None:
    """How many filled rows of the outcome inform a coefficient, and what they are called; None
    when no count per level of the table is recorded. ``counts`` holds the rows of each level in
    the order of the values; a level under the minimum cell counts as no event.

    A number counts its rows. Two levels or nominal levels count the rarest level, the events of
    the weakest contrast. Ordered levels count the smaller side of the most balanced cut, because
    a proportional odds model uses every cut and so knows at least what that one cut knows."""
    distinct = _summary(variable).get("n_distinct")
    if distinct is not None and distinct < 2:
        return 0, "events"
    if not reads_levels(variable):
        return int(_summary(variable).get("n_valid") or 0), "complete rows"
    if counts is None:
        return None
    rows = [count or 0 for count in counts]
    if len(rows) < 2:
        return 0, "events"
    if _measure(variable) != "ordinal":
        return min(rows), "events"
    total, below, best = sum(rows), 0, 0
    for count in rows[:-1]:
        below += count
        best = max(best, min(below, total - below))
    return best, "events"


def _parameters(columns: Sequence[str], variables: Mapping[str, Mapping[str, Any]]) -> int:
    """One per number or ordered column, one less than the levels of a nominal column."""
    total = 0
    for column in columns:
        variable = variables.get(column)
        nominal = variable is not None and _measure(variable) == "nominal"
        levels = (_summary(variable).get("n_distinct") or 2) if nominal and variable else 2
        total += max(levels - 1, 1)
    return total


def _strength(
    exposure: str, outcome: str, facts: PairFacts, limits: DatasetSettings
) -> tuple[PairDimension, bool]:
    """The information per parameter in the confirming part, and whether the pair cannot show an
    association: under the floor, or with no count to tell."""
    complete, share = facts.complete.get((exposure, outcome)), facts.confirmation_share
    variable = facts.variables.get(outcome)
    informative = (
        None if variable is None else _informative(variable, facts.level_counts.get(outcome))
    )
    if complete is None or variable is None or informative is None or share is None:
        reason = (
            f"no count of the information about {outcome} in the rows that confirm is recorded, "
            "so the pair stays descriptive"
        )
        return PairDimension(status="unknown", reason=reason), True
    filled, word = informative
    valid = int(_summary(variable).get("n_valid") or 0)
    count = filled * complete / valid * share if valid else 0.0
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
    first = finding.check_id in _FIRST_COLUMN_CHECKS
    named = set(finding.columns[:1] if first else finding.columns)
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
        f"only a model said that {r['column']} measures what the question asks; the researcher "
        "has not confirmed it"
        for r in facts.question_map
        if r["column"] in (exposure, outcome)
        and r["coverage"] in ("exact", "derived")
        and r.get("coverage_by") != "researcher"
    ]
    reasons += [
        f"check {f.check_id} reports a problem with {', '.join(f.columns)}"
        for f in facts.findings
        if f.check_id in _MEASUREMENT_CHECKS and _touches(f, exposure, outcome)
    ]
    if reasons:
        return PairDimension(status="limited", reason="; ".join(reasons))
    if blind := _not_judged(_MEASUREMENT_SCREENS, (exposure, outcome), facts):
        return PairDimension(status="unknown", reason=blind)
    return PairDimension(status="ok")


def _timing(exposure: str, outcome: str) -> PairDimension:
    reason = (
        f"the time order of {exposure} and {outcome} is not confirmed: the researcher is asked it "
        "only after there are hypotheses"
    )
    return PairDimension(status="unknown", reason=reason)


def _missing(
    exposure: str, outcome: str, facts: PairFacts, limits: DatasetSettings
) -> PairDimension:
    complete = facts.complete.get((exposure, outcome))
    if complete is None or not facts.n_rows:
        return PairDimension(status="unknown", reason="no count of complete rows is recorded")
    lost = facts.n_rows - complete
    if 0 < lost < limits.min_cell:
        said = f"fewer than {limits.min_cell} of {facts.n_rows}"
    elif 0 < complete < limits.min_cell:  # the rows left over would be named by subtraction
        said = f"more than {facts.n_rows - limits.min_cell} of {facts.n_rows}"
    else:
        said = f"{lost} of {facts.n_rows}"
    text = f"{said} rows are not complete on the pair and its covariates"
    if lost / facts.n_rows >= limits.pair_missing_share_max:
        return PairDimension(status="limited", reason=text)
    read = (exposure, outcome, *covariates_of(facts.question_map, exposure, outcome))
    explained = [
        f.columns[0]
        for f in facts.findings
        if f.check_id == "missing_model" and f.columns and f.columns[0] in read
    ]
    if explained:
        reason = f"{text}; other columns predict where {', '.join(explained)} is empty"
        return PairDimension(status="limited", reason=reason)
    not_random = [
        c for f in facts.findings if f.check_id == "little_mcar" for c in f.columns if c in read
    ]
    if not_random:
        reason = (
            f"{text}; Little's test rejects that the cells of {', '.join(not_random)} are "
            "missing completely at random"
        )
        return PairDimension(status="limited", reason=reason)
    if blind := _not_judged(_MISSING_SCREENS, read, facts):
        return PairDimension(status="unknown", reason=f"{text}; {blind}")
    return PairDimension(status="ok", reason=text if lost else "")


def _no_contrast(
    variable: Mapping[str, Any] | None, counts: Sequence[int | None] | None, min_cell: int
) -> bool:
    """Whether a column holds one value only, or at most one level with rows enough to be
    compared; ``counts`` are its rows per level, a level under the minimum cell is None."""
    if variable is None:
        return False
    distinct = _summary(variable).get("n_distinct")
    if distinct is not None and distinct < 2:
        return True
    if not reads_levels(variable) or counts is None:
        return False
    return sum(c is not None and c >= min_cell for c in counts) < 2


def _positivity(exposure: str, outcome: str, facts: PairFacts, min_cell: int) -> PairDimension:
    if _no_contrast(facts.variables.get(exposure), facts.level_counts.get(exposure), min_cell):
        return PairDimension(status="limited", reason=f"{exposure} has no contrast to compare")
    if any(f.check_id == "positivity" and f.columns[:1] == [exposure] for f in facts.findings):
        reason = f"for some rows the chance of a level of {exposure} is far from its overall share"
        return PairDimension(status="limited", reason=reason)
    # the check judges the exposure against its covariates; the outcome takes no part
    if reason := _not_judged(("positivity",), (exposure,), facts):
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
    many_levels = _measure(x) == "nominal" and not _two_levels(x)
    return (y["measure"] in _NUMERIC or _two_levels(y)) and not many_levels


def _icc_blind_to(exposure: str, facts: PairFacts) -> str | None:
    """Why check ``cluster_icc`` did not look at the exposure, or None when it did: the check reads
    the measured numbers only, never an identifier, a text or an outcome."""
    variable = facts.variables.get(exposure)
    if exposure in _columns(facts.question_map, "outcome"):
        why = "it does not read an outcome"
    elif variable is None or variable["type"] != "numeric" or variable.get("kind") == "identifier":
        why = "it reads measured numbers only"
    else:
        return None
    return f"check cluster_icc did not look at {exposure}: {why}"


def _covered(facts: PairFacts) -> set[str]:
    """The groups whose resemblance the analysis answers: the unit it clusters by, and each
    repeating unit with more units than it, read as nested in it (standard errors clustered by a
    coarse unit allow any resemblance among the rows inside it). A coarser group is not covered."""
    if facts.analysis_unit is None:
        return set()
    sizes = {u["column"]: int(u["n_units"]) for u in facts.repeated}
    coarse = sizes.get(facts.analysis_unit)
    finer = {c for c, n in sizes.items() if coarse is not None and n > coarse}
    return {facts.analysis_unit, *finer}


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
        - _covered(facts)
    )
    if groups:
        reason = f"rows within {', '.join(groups)} resemble each other and nothing clusters by it"
        return PairDimension(status="limited", reason=reason)
    blind = _not_judged(("cluster_icc",), (exposure,), facts) or _icc_blind_to(exposure, facts)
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
        if attributes.get("confirmed"):
            return PairDimension(status="ok")
        reason = f"the sample is stated as {sampling}, and the researcher has not confirmed it"
        return PairDimension(status="unknown", reason=reason)
    reason = "it is not known whether the sample stands for the larger set"
    return PairDimension(status="unknown", reason=reason)


def pair_fitness(facts: PairFacts, limits: DatasetSettings) -> list[PairFitness]:
    """One entry per exposure and outcome pair of the question map."""
    found = []
    for exposure, outcome in pairs_of(facts.question_map):
        strength, under_floor = _strength(exposure, outcome, facts, limits)
        no_contrast = _no_contrast(
            facts.variables.get(exposure), facts.level_counts.get(exposure), limits.min_cell
        )
        found.append(
            PairFitness(
                exposure=exposure,
                outcome=outcome,
                timing=_timing(exposure, outcome),
                measurement=_measurement(exposure, outcome, facts),
                sample_strength=strength,
                missing=_missing(exposure, outcome, facts, limits),
                positivity=_positivity(exposure, outcome, facts, limits.min_cell),
                cluster=_cluster(exposure, outcome, facts, limits),
                generalisation=_generalisation(facts),
                claim_ceiling=DESCRIPTIVE if under_floor or no_contrast else ASSOCIATION,
            )
        )
    return found
