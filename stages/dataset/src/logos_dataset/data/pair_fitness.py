"""How far one exposure and outcome pair of the question map can carry a claim.

Each dimension is read from what code measured: the findings of the screening checks, the data card
and the rows complete on the pair. The ceiling follows from the dimensions alone:

    descriptive  the pair cannot show an association: too little information per parameter, an
                 outcome that does not vary, an exposure with no contrast, or one column that
                 copies or leaks the other, so that their link is mechanical
    association  every other pair

A dimension code could not count stays unknown: it is no evidence either way, so it neither lowers
the ceiling nor reads as ok, and the reason says what is missing.

This stage never publishes a causal ceiling: a later stage opens a causal claim. The timing of a
pair reads the tier the researcher gave the outcome on the timeline (before, concurrent or after
the exposure); a tier nobody confirmed, or none, leaves the timing unknown.

Generalisation describes who the result speaks for, and it leaves the ceiling where it is: the
ceiling follows from what the pair can show, and the sample can only change whom that is shown
for. A sample picked by something tied to both the exposure and the outcome also bends the link
itself inside the sample, so the reason names the columns that tell the rows with an outcome from
the rows without it, and says that the link holds for the sample only when it is self-selected.
What a model states about the source can only add a warning, and gives no ok until the
researcher confirms it. A failing rule only a model wrote is a finding under its own check id,
which no dimension reads."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

from logos_contract.handoff_dataset import (
    ASSOCIATION,
    DESCRIPTIVE,
    FLOOR_CEILING,
    MEASURE_ASSUMED,
    MIXED_UNIT,
    NEAR_COPY,
    SCALE_SHIFT,
    TIME_TIERS,
    UNIT_BREAK,
    Claim,
    Finding,
    PairDimension,
    PairFitness,
)
from logos_tables.power import correlation_mde, normal_two_group_mde
from logos_tables.profiling import is_merged

from logos_dataset.settings import DatasetSettings

#: The samplings that are not a draw by chance: the people who took part chose to, or were within
#: reach. Their results describe these people, not the larger group.
NON_PROBABILITY = ("self_selected", "convenience")
#: The checks that say a column may not measure what it is read as. A check of the shape of a
#: column (rounding, zero inflation, sparse levels) is left out: the plan answers it by its model.
_MEASUREMENT_CHECKS = frozenset(
    {FLOOR_CEILING, "leakage", NEAR_COPY, SCALE_SHIFT, UNIT_BREAK, MIXED_UNIT, MEASURE_ASSUMED}
)
#: The measurement checks about a relation between two columns: they touch a pair only when both
#: of its columns are named.
_RELATION_CHECKS = frozenset({"leakage", NEAR_COPY})
#: The check that names a column closely linked to an outcome whose order nobody confirmed.
ORDER_UNCONFIRMED = "order_unconfirmed"
#: The measurement anomalies that name the mismeasured column first and then the column that
#: groups or orders the rows: only the first may be mismeasured.
_FIRST_COLUMN_CHECKS = frozenset({SCALE_SHIFT, UNIT_BREAK, MIXED_UNIT})
#: The screening checks each dimension reads, in the registry of ``logos_tables.screening``: a
#: check that was skipped, or that has not run, on a column of the pair leaves the dimension
#: unknown, because no finding of it then means nothing was found. ``shapes`` is the reading of the
#: shape of every numeric column that ``floor_ceiling`` builds on; ``near_copy``, ``scale_shift``,
#: ``unit_break`` and ``mixed_unit`` are anomalies of the table that the prelude marks when the
#: answer that finds them was withheld, and ``measure_assumed`` is no check that can be skipped.
#:
#:     measurement  floor_ceiling, shapes, leakage, near_copy, scale_shift, unit_break, mixed_unit
#:     missing      value_completeness, missing_model, little_mcar
#:     positivity   positivity
#:     cluster      cluster_icc
#:
#: timing and sample_strength read no screening check; generalisation reads ``completers``.
_MEASUREMENT_SCREENS = (
    FLOOR_CEILING,
    "shapes",
    "leakage",
    NEAR_COPY,
    SCALE_SHIFT,
    UNIT_BREAK,
    MIXED_UNIT,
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
#: Kinds of column whose values the cluster check does not read as levels of a category.
_NOT_CATEGORIES = ("identifier", "free_text", "multi_response")
_GROUPS_SHOWN = 3  # groups named in the reason of the cluster dimension
_WHO_ANSWERED_NAMED = 3  # the columns the reason of generalisation names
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
    screening), and is None until the screening has run. ``ordered`` holds, per column, the labels
    lowest first in an order the researcher confirmed: such a column is counted as ordinal."""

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
    ordered: Mapping[str, Sequence[str]] = field(default_factory=dict)
    # the groups the cluster check read and found no resemblance in (``columns``, ``counts``,
    # ``statistic``): a reading of the table, which no finding is
    read_clear: Sequence[Mapping[str, Any]] = ()
    # the columns someone stated group rows: the only groups the cluster check reads
    groupings: Sequence[str] = ()
    # the tier of each column on the timeline, relative to the exposure (the researcher's word
    # once confirmed, else a proposal)
    times: Mapping[str, Claim] = field(default_factory=dict)
    timing_reference: str | None = None


def _skip_reaches(check_id: str, columns: set[str], read: set[str]) -> bool:
    if not columns:
        return True
    return read <= columns if check_id in _PAIR_SKIPS else bool(columns & read)


def _not_judged(
    check_ids: Sequence[str],
    columns_read: Sequence[str],
    facts: PairFacts,
    also_fine: frozenset[tuple[str, str]] = frozenset(),
) -> str | None:
    """Why the checks of a dimension say nothing about the pair, or None when each looked at it. No
    finding means that nothing was found only when the check ran. ``columns_read`` are the columns
    of the pair whose skip matters to the dimension. An entry of ``skipped_checks`` with no columns
    means the whole check did not run; one named ``screening`` with no columns means no check of the
    screening did. A skip in ``also_fine`` is one the caller says in its own words."""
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
            if (check_id, reason) in _NOTHING_TO_JUDGE | also_fine:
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
    """The measure the dimensions count with. A model's ordered levels of nominal text are a
    proposal, and until someone confirms it the levels are counted as the profile read them; a
    model's reading of whole numbers is the measure the later stages read."""
    proposed = variable.get("measure_source") == "llm" and variable.get("type") == "string"
    return "nominal" if proposed else variable["measure"]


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


def _weakest_contrast(variable: Mapping[str, Any], counts: Sequence[int]) -> tuple[int, int]:
    """The two group sizes of the comparison of an exposure that sees least. Nominal levels compare
    the rarest with the largest, the best reference a dummy coding can take. Ordered levels are
    weighed by their most balanced cut, as a trend reads every cut."""
    if _measure(variable) != "ordinal":
        return min(counts), max(counts)
    total, below, best = sum(counts), 0, 0
    for count in counts[:-1]:
        below += count
        best = max(best, min(below, total - below))
    return best, total - best


def weakest_arms(
    exposures: Sequence[str],
    variables: Mapping[str, Mapping[str, Any]],
    level_counts: Mapping[str, Sequence[int | None]],
) -> tuple[int, int] | None:
    """The two group sizes of the exposure whose weakest comparison is the most unequal, or None
    when no exposure reads its rows per level. Sizes the split by the real arms."""
    arms = []
    for exposure in exposures:
        variable = variables.get(exposure)
        counts = [c for c in level_counts.get(exposure) or [] if c]
        if variable is not None and reads_levels(variable) and len(counts) >= 2:
            arms.append(_weakest_contrast(variable, counts))
    return min(arms, key=lambda a: min(a) / sum(a), default=None)


def weakest_arm_name(
    exposures: Sequence[str],
    variables: Mapping[str, Mapping[str, Any]],
    level_counts: Mapping[str, Sequence[int | None]],
    levels_of: Callable[[Mapping[str, Any]], Sequence[str]],
) -> str | None:
    """Which group is the smaller one of ``weakest_arms``, as ``exposure = level`` when its level
    is known (the counts line up with the levels the card lists) and as the exposure alone
    otherwise; None when no exposure reads its rows per level."""
    best: tuple[float, str] | None = None
    for exposure in exposures:
        variable = variables.get(exposure)
        raw = list(level_counts.get(exposure) or [])
        counts = [c for c in raw if c]
        if variable is None or not reads_levels(variable) or len(counts) < 2:
            continue
        arms = _weakest_contrast(variable, counts)
        share = min(arms) / sum(arms)
        names = list(levels_of(variable))
        name = exposure
        if _measure(variable) != "ordinal" and len(names) == len(raw) and all(raw):
            name = f"{exposure} = {names[raw.index(min(raw))]}"
        if best is None or share < best[0]:
            best = (share, name)
    return None if best is None else best[1]


def _confirming_arms(
    exposure: str, complete: int, share: float, facts: PairFacts
) -> tuple[float, float] | None:
    """The expected sizes of the two groups of the weakest comparison of ``exposure`` in the rows
    that confirm, or None when the exposure does not read its rows per level."""
    variable = facts.variables.get(exposure)
    if not reads_levels(variable) or variable is None:
        return None
    counts = [c for c in facts.level_counts.get(exposure) or [] if c]
    valid = int(_summary(variable).get("n_valid") or 0)
    if len(counts) < 2 or not valid:
        return None
    scale = complete / valid * share
    one, other = (n * scale for n in _weakest_contrast(variable, counts))
    return None if one <= 0 or other <= 0 else (one, other)


def _pair_mde(
    exposure: str,
    complete: int | None,
    share: float | None,
    facts: PairFacts,
    limits: DatasetSettings,
) -> tuple[float | None, str | None]:
    """The smallest effect the rows that confirm detect for one pair, and its unit. Two groups
    give a standardised difference of means, a number a correlation; with no split every row
    confirms."""
    if complete is None:
        return None, None
    share = 1.0 if share is None else share
    arms = _confirming_arms(exposure, complete, share, facts)
    if arms is not None:
        found = normal_two_group_mde(*arms, limits.split_alpha, limits.split_power)
        return (
            found,
            "standard deviations of the outcome (approximate, before the method is chosen)",
        )
    variable = facts.variables.get(exposure)
    rows = complete * share
    if variable is not None and not reads_levels(variable) and rows > 3:
        return correlation_mde(rows, limits.split_alpha, limits.split_power), (
            "correlation (approximate, before the method is chosen)"
        )
    return None, None


def _weak_contrast(
    exposure: str, complete: int, share: float, facts: PairFacts, limits: DatasetSettings
) -> str | None:
    """What the rows that confirm cannot show about ``exposure``, or None. A level under the
    minimum cell is left out: no analysis can compare it, and the positivity of the pair says when
    too few remain. This warns only: the power of the planned analysis is computed later."""
    arms = _confirming_arms(exposure, complete, share, facts)
    if arms is None:
        return None
    effect = normal_two_group_mde(*arms, limits.split_alpha, limits.split_power)
    if effect <= limits.split_effect_size:
        return None
    return (
        f"the weakest comparison of {exposure} shows only a difference of {effect:.2f} standard "
        f"deviations or more in the rows that confirm; {limits.split_effect_size:g} is wanted"
    )


def _strength(
    exposure: str, outcome: str, facts: PairFacts, limits: DatasetSettings
) -> tuple[PairDimension, bool]:
    """The information per parameter in the confirming part, and whether the pair cannot show an
    association: under the floor. With no count to tell the dimension is unknown and the pair is
    not under the floor, since a missing count is no evidence of a thin one. A rare level of the
    exposure limits the strength and does not move the ceiling."""
    complete, share = facts.complete.get((exposure, outcome)), facts.confirmation_share
    variable = facts.variables.get(outcome)
    informative = (
        None if variable is None else _informative(variable, facts.level_counts.get(outcome))
    )
    if complete is None or variable is None or informative is None or share is None:
        reason = (
            f"no count of the information about {outcome} in the rows that confirm is recorded, "
            "so whether it is enough is not known"
        )
        return PairDimension(status="unknown", reason=reason), False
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
    weak = _weak_contrast(exposure, complete, share, facts, limits)
    if per_parameter < limits.pair_strength_per_parameter:
        wanted = f"at least {limits.pair_strength_per_parameter:g} are wanted"
        reason = "; ".join(part for part in (text, wanted, weak) if part)
        return PairDimension(status="limited", reason=reason), (
            per_parameter < limits.pair_floor_per_parameter
        )
    if weak:
        return PairDimension(status="limited", reason=f"{text}; {weak}"), False
    return PairDimension(status="ok", reason=text), False


def named_columns(kind: str, columns: Sequence[str]) -> list[str]:
    """The columns a finding or an anomaly of ``kind`` may be about: for a unit anomaly only the
    first, the column that may be mismeasured; the second only groups or orders the rows."""
    return list(columns[:1] if kind in _FIRST_COLUMN_CHECKS else columns)


def _touches(finding: Finding, exposure: str, outcome: str) -> bool:
    named = set(named_columns(finding.check_id, finding.columns))
    if finding.check_id in _RELATION_CHECKS:
        return {exposure, outcome} <= named
    return bool({exposure, outcome} & named)


def _is_defect(finding: Finding, limits: DatasetSettings) -> bool:
    """Whether a measurement finding says the column may not measure what it is read as. An end of
    a scale that holds fewer rows than ``floor_ceiling_share``, and the zeros an outcome is
    reported with, are reported for the researcher to read and say that they are no defect."""
    if finding.check_id != FLOOR_CEILING or finding.statistic is None:
        return True
    if finding.statistic.name == "zero_share":
        return False
    return float(finding.statistic.value) >= limits.floor_ceiling_share


def _measurement(
    exposure: str, outcome: str, facts: PairFacts, limits: DatasetSettings
) -> PairDimension:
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
    # one reason per check and columns: a check that reports both ends of a scale on one column
    # gives two findings of it
    reasons += [
        f"check {check_id} reports a problem with {', '.join(columns)}"
        for check_id, columns in dict.fromkeys(
            (f.check_id, tuple(f.columns))
            for f in facts.findings
            if f.check_id in _MEASUREMENT_CHECKS
            and _touches(f, exposure, outcome)
            and _is_defect(f, limits)
        )
    ]
    if reasons:
        return PairDimension(status="limited", reason="; ".join(reasons))
    if blind := _not_judged(_MEASUREMENT_SCREENS, (exposure, outcome), facts):
        return PairDimension(status="unknown", reason=blind)
    return PairDimension(status="ok")


_TIER_WORDS = {
    "before": "before the exposure",
    "concurrent": "at the same time as the exposure",
    "after": "after the exposure",
}


def _tier(facts: PairFacts, column: str) -> tuple[str, bool] | None:
    """The tier of ``column`` relative to the exposure and whether the researcher confirmed it;
    None when no tier is placed."""
    claim = facts.times.get(column)
    if claim is None or claim.value not in TIME_TIERS:
        return None
    return str(claim.value), claim.status == "confirmed" and claim.source == "researcher"


def _timing(exposure: str, outcome: str, facts: PairFacts) -> PairDimension:
    if facts.timing_reference is not None and exposure != facts.timing_reference:
        return PairDimension(
            status="unknown", reason=f"no timing relative to {exposure} is recorded"
        )
    placed = _tier(facts, outcome)
    after = [
        c
        for c in covariates_of(facts.question_map, exposure, outcome)
        if (t := _tier(facts, c)) and t == ("after", True)
    ]
    mediators = "".join(
        f"; {c} was recorded after {exposure}, so it is a possible mediator and not a column to "
        "adjust for"
        for c in after
    )
    if placed is not None:
        word, confirmed = placed
        said = f"{outcome} was recorded {_TIER_WORDS[word]} {exposure}"
        if not confirmed:
            return PairDimension(
                status="unknown",
                reason=f"{said} by a proposal the researcher has not confirmed{mediators}",
            )
        if word == "after":
            return PairDimension(status="ok", reason=f"{said}, as the researcher said{mediators}")
        return PairDimension(
            status="limited",
            reason=f"{said}, as the researcher said, so {exposure} is not shown to come "
            f"first{mediators}",
        )
    reason = f"the time order of {exposure} and {outcome} is not confirmed by the researcher"
    if any(
        f.check_id == ORDER_UNCONFIRMED and set(f.columns) == {exposure, outcome}
        for f in facts.findings
    ):
        reason += (
            f"; {exposure} is closely linked to {outcome} and may have been recorded after it, "
            "so it is not an exposure that was fixed first"
        )
    return PairDimension(status="unknown", reason=reason + mediators)


def _lost_said(n_rows: int, complete: int, min_cell: int) -> str:
    """The rows not complete, in words that name no count below the minimum cell."""
    lost = n_rows - complete
    if 0 < lost < min_cell:
        return f"fewer than {min_cell} of {n_rows}"
    if 0 < complete < min_cell:  # the rows left over would be named by subtraction
        return f"more than {n_rows - min_cell} of {n_rows}"
    return f"{lost} of {n_rows}"


def incomplete_reason(counted: Mapping[str, Any], limits: DatasetSettings) -> str | None:
    """The limit of the question when more than ``most_rows_incomplete_share`` of the rows are not
    complete on its weakest pair, or None. ``counted`` holds ``rows`` and the ``pairs``
    (exposure, outcome, complete rows)."""
    rows, pairs = counted.get("rows"), counted.get("pairs")
    if not rows or not pairs:
        return None
    exposure, outcome, complete = min(pairs, key=lambda pair: pair[2])
    if (rows - complete) / rows <= limits.most_rows_incomplete_share:
        return None
    return (
        f"most rows cannot answer this question: {_lost_said(rows, complete, limits.min_cell)} "
        f"rows are not complete on {exposure}, {outcome} and their covariates, so a result speaks "
        "only for the rows that are complete"
    )


def _empty_cell_kinds(read: Sequence[str], facts: PairFacts) -> list[str]:
    """What the empty cells of each column read are: at levels where no row has a value, on rows
    that stopped before it, or left blank. The words state what the table shows; whether those
    rows were asked the question is for the researcher."""
    kinds = {f.columns[0]: f for f in facts.findings if f.check_id == "blank_kinds" and f.columns}
    readings = {
        f.columns[0]: f.explanation
        for f in facts.findings
        if f.check_id == "gated_missing" and f.columns and f.explanation
    }
    said = []
    for column in dict.fromkeys(read):
        if column in readings:
            said.append(f"{column}: a model reads its empty cells as follows: {readings[column]}")
        finding = kinds.get(column)
        if finding is None:
            continue
        counts = finding.counts
        if counts.get("n_not_asked") is None:
            said.append(f"{column}: the kinds of its empty cells hold too few rows to show")
            continue
        said.append(
            f"{column}: {counts['n_not_asked']} at levels where no row has a value, "
            f"{counts['n_stopped']} on rows that stopped before it, {counts['n_left_blank']} left "
            "blank"
        )
    return said


def _missing(
    exposure: str, outcome: str, facts: PairFacts, limits: DatasetSettings
) -> PairDimension:
    complete = facts.complete.get((exposure, outcome))
    if complete is None or not facts.n_rows:
        return PairDimension(status="unknown", reason="no count of complete rows is recorded")
    lost = facts.n_rows - complete
    said = _lost_said(facts.n_rows, complete, limits.min_cell)
    base = f"{said} rows are not complete on the pair and its covariates"
    read = (exposure, outcome, *covariates_of(facts.question_map, exposure, outcome))
    text = "; ".join([base, *_empty_cell_kinds(read, facts)])
    explained = [
        f.columns[0]
        for f in facts.findings
        if f.check_id == "missing_model" and f.columns and f.columns[0] in read
    ]
    if explained:
        text = f"{text}; other columns predict where {', '.join(explained)} is empty"
    not_random = [
        c for f in facts.findings if f.check_id == "little_mcar" for c in f.columns if c in read
    ]
    if not_random:
        text = (
            f"{text}; Little's test of a set of numeric columns that includes "
            f"{', '.join(not_random)} rejects that their cells are missing completely at random: "
            "it is one test of those columns together and does not say which column is to blame"
        )
    if explained or not_random or lost / facts.n_rows >= limits.pair_missing_share_max:
        return PairDimension(status="limited", reason=text)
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


def _tiny_levels(
    variable: Mapping[str, Any] | None, counts: Sequence[int | None] | None, min_cell: int
) -> str:
    """The levels of a column with too few rows to compare, as "level a is empty, level b"; empty
    when the column lists no level."""
    if variable is None or not reads_levels(variable) or counts is None:
        return ""
    values = [str(v.get("value")) for v in variable.get("values") or []]
    named = [
        f"level {value} is empty" if count == 0 else f"level {value}"
        for value, count in zip(values, counts, strict=False)
        if count is None or count < min_cell
    ]
    return ", ".join(named)


def _positivity(exposure: str, outcome: str, facts: PairFacts, min_cell: int) -> PairDimension:
    if _no_contrast(facts.variables.get(exposure), facts.level_counts.get(exposure), min_cell):
        tiny = _tiny_levels(
            facts.variables.get(exposure), facts.level_counts.get(exposure), min_cell
        )
        reason = f"{exposure} has no contrast to compare"
        if tiny:
            reason += f": {tiny} (fewer than {min_cell} rows each)"
        return PairDimension(status="limited", reason=reason)
    if found := [
        f for f in facts.findings if f.check_id == "positivity" and f.columns[:1] == [exposure]
    ]:
        reason = f"for some rows the chance of a level of {exposure} is far from its overall share"
        counts = found[0].counts
        outside, rows = counts.get("n_outside"), counts.get("n_rows")
        strata = ", ".join(found[0].columns[1:])
        if outside is not None and rows is not None:
            reason = (
                f"for {outside} of {rows} rows the chance of a level of {exposure} is far from "
                "its overall share, so that level is nearly empty among them"
            )
        if strata:
            reason += f" (rows alike on {strata})"
        return PairDimension(status="limited", reason=reason)
    # the check judges the exposure against its covariates; the outcome takes no part
    no_covariate = not covariates_of(facts.question_map, exposure, outcome)
    skips_fine = frozenset({("positivity", "no_covariates")}) if no_covariate else frozenset()
    if reason := _not_judged(("positivity",), (exposure,), facts, skips_fine):
        return PairDimension(status="unknown", reason=reason)
    if no_covariate:
        return PairDimension(status="unknown", reason=no_covariate_reason(exposure))
    return PairDimension(status="ok")


def no_covariate_reason(exposure: str) -> str:
    """The positivity reason of a pair whose question names no covariate; the plan may name them
    later, so the snapshot also records it as a limit a later record settles."""
    return (
        f"the question names no covariate, so nothing shows whether every kind of row could "
        f"have received each level of {exposure}"
    )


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
    measured numbers and the levels of a categorical exposure, never an identifier, a text, a
    column of several answers or an outcome."""
    variable = facts.variables.get(exposure)
    if exposure in _columns(facts.question_map, "outcome"):
        why = "it does not read an outcome"
    elif variable is None or variable.get("kind") in _NOT_CATEGORIES:
        why = "it reads numbers and the levels of a categorical exposure only"
    else:
        return None
    return f"check cluster_icc did not look at {exposure}: {why}"


def _group_weight(finding: Finding) -> float:
    """How much a finding looks like a true group of rows: many units, and many rows in each. A
    column of many thin values has few rows per unit and a coarse column has few units; both weigh
    little whichever is the smaller."""
    units, rows = finding.counts.get("n_units") or 0, finding.counts.get("n_rows") or 0
    return min(units, rows / units) if units else 0.0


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


def _unsettled(facts: PairFacts, covered: set[str]) -> str | None:
    """Why a grouping someone stated is neither covered by the analysis nor read clear, or None
    when each is. A group the check skipped is named with its reason, and a group it never
    reported on is named as not read."""
    clear = {c for r in facts.read_clear for c in (r.get("columns") or [])[:1]}
    why = {
        s["columns"][0]: s.get("reason", "skipped")
        for s in facts.skipped_checks or []
        if s["check_id"] == "cluster_icc" and s.get("columns")
    }
    left = [g for g in facts.groupings if g not in covered and g not in clear]
    if not left:
        return None
    return "; ".join(
        f"{g} was not read as a group of rows ({why.get(g, 'not_read')})" for g in left
    )


def _cluster(
    exposure: str, outcome: str, facts: PairFacts, limits: DatasetSettings
) -> PairDimension:
    units = [
        u["column"]
        for u in facts.repeated
        if not u.get("found") or int(u["n_units"]) >= limits.split_min_units
    ]
    covered = _covered(facts)
    found = [
        f
        for f in facts.findings
        if f.check_id == "cluster_icc"
        and {exposure, outcome} & set(f.columns[1:])
        and f.columns[0] not in covered
    ]
    groups = [f.columns[0] for f in sorted(found, key=_group_weight, reverse=True)]
    if groups:
        shown = groups[:_GROUPS_SHOWN]
        named = ", ".join(shown[:-1]) + f" and {shown[-1]}" if len(shown) > 1 else shown[0]
        more = f"; {len(groups) - len(shown)} more columns group the rows the same way"
        reason = (
            f"rows within {named} resemble each other and nothing clusters by them"
            f"{more if groups[len(shown) :] else ''}"
        )
        return PairDimension(status="limited", reason=reason)
    blind = _not_judged(("cluster_icc",), (exposure,), facts) or _icc_blind_to(exposure, facts)
    if not units:
        if blind:
            return PairDimension(status="unknown", reason=blind)
        if not facts.groupings:
            return PairDimension(status="unknown", reason="no grouping of rows is stated")
        if left := _unsettled(facts, covered):
            return PairDimension(status="unknown", reason=left)
        return PairDimension(status="ok")
    if facts.analysis_unit is None:
        reason = f"rows repeat a unit ({', '.join(units)}) with too few units to cluster by"
        return PairDimension(status="limited", reason=reason)
    if not _clusters_errors(exposure, outcome, facts):
        reason = f"rows repeat {facts.analysis_unit} and no family for this pair clusters by it"
        return PairDimension(status="limited", reason=reason)
    if blind:
        return PairDimension(status="unknown", reason=blind)
    if left := _unsettled(facts, covered):
        return PairDimension(status="unknown", reason=left)
    return PairDimension(
        status="ok", reason=f"a linear or logistic regression clusters by {facts.analysis_unit}"
    )


def _who_answered(outcome: str, facts: PairFacts) -> str | None:
    """The columns that tell the rows with a value of the outcome from the rows without it, the
    strongest first, or None when no column does. The comparison reads only the mask of the
    outcome."""
    found = sorted(
        (f for f in facts.findings if f.check_id == "completers" and f.columns[:1] == [outcome]),
        key=lambda f: -(f.statistic.value if f.statistic else 0.0),
    )
    if not found:
        return None
    named = ", ".join(f.columns[1] for f in found[:_WHO_ANSWERED_NAMED])
    return f"the rows with {outcome} differ from the rows without it most in {named}"


def _generalisation(outcome: str, facts: PairFacts) -> PairDimension:
    attributes = facts.attributes
    if not attributes:
        return PairDimension(status="unknown", reason="the source attributes are not stated")
    limits: list[str] = []
    if attributes.get("design") in _LONGITUDINAL_DESIGNS or (facts.time_columns and facts.repeated):
        limits.append(
            "the rows follow units over time: this stage is proven on cross-sections only"
        )
    sampling, represents = attributes.get("sampling"), attributes.get("represents")
    self_selected = sampling in NON_PROBABILITY or represents == "no"
    if self_selected:
        limits.append(f"the sample ({sampling}) does not stand for the larger set")
    if who := _who_answered(outcome, facts):
        limits.append(
            f"{who}, so a result describes the people who answered"
            + (": any link found holds for this sample only" if self_selected else "")
        )
    if limits:
        return PairDimension(status="limited", reason="; ".join(limits))
    if sampling == "census" or (sampling == "probability" and represents == "yes"):
        if attributes.get("confirmed"):
            return PairDimension(status="ok")
        reason = f"the sample is stated as {sampling}, and the researcher has not confirmed it"
        return PairDimension(status="unknown", reason=reason)
    reason = "it is not known whether the sample stands for the larger set"
    return PairDimension(status="unknown", reason=reason)


def _read_ordered(facts: PairFacts) -> PairFacts:
    """``facts`` with each column of ``ordered`` read as ordinal levels in the order given, with
    the rows of each level in that order. An order that does not list exactly the levels the card
    names, or a column that is a number, is left as profiled."""
    variables, counts = dict(facts.variables), dict(facts.level_counts)
    for column, labels in facts.ordered.items():
        variable = variables.get(column)
        if variable is None or variable["measure"] not in ("nominal", "ordinal"):
            continue
        rows = {
            x["value"]: x.get("count")
            for x in variable.get("values") or []
            if not x.get("missing") and not is_merged(x["value"])
        }
        if len(set(labels)) != len(labels) or set(labels) != set(rows):
            continue
        by_label = {x["value"]: x for x in variable["values"]}
        variables[column] = {
            **variable,
            "measure": "ordinal",
            "measure_source": "researcher",
            "values": [by_label[label] for label in labels]
            + [x for x in variable["values"] if x["value"] not in rows],
        }
        counts[column] = [rows[label] for label in labels]
    return replace(facts, variables=variables, level_counts=counts)


def pair_fitness(facts: PairFacts, limits: DatasetSettings) -> list[PairFitness]:
    """One entry per exposure and outcome pair of the question map."""
    facts = _read_ordered(facts)
    found = []
    for exposure, outcome in pairs_of(facts.question_map):
        strength, under_floor = _strength(exposure, outcome, facts, limits)
        no_contrast = _no_contrast(
            facts.variables.get(exposure), facts.level_counts.get(exposure), limits.min_cell
        )
        copied = any(
            f.check_id in _RELATION_CHECKS and _touches(f, exposure, outcome)
            for f in facts.findings
        )
        mde, mde_unit = _pair_mde(
            exposure,
            facts.complete.get((exposure, outcome)),
            facts.confirmation_share,
            facts,
            limits,
        )
        found.append(
            PairFitness(
                mde=mde,
                mde_unit=mde_unit,
                exposure=exposure,
                outcome=outcome,
                timing=_timing(exposure, outcome, facts),
                measurement=_measurement(exposure, outcome, facts, limits),
                sample_strength=strength,
                missing=_missing(exposure, outcome, facts, limits),
                positivity=_positivity(exposure, outcome, facts, limits.min_cell),
                cluster=_cluster(exposure, outcome, facts, limits),
                generalisation=_generalisation(outcome, facts),
                claim_ceiling=(
                    DESCRIPTIVE if under_floor or no_contrast or copied else ASSOCIATION
                ),
            )
        )
    return found


def exploratory_pair_fitness(
    exposure: str,
    outcome: str,
    lead_id: str,
    n: int,
    exploration_n: int | None,
    facts: PairFacts,
    limits: DatasetSettings,
) -> PairFitness:
    """Assess the pair described by the lead using exploration counts and recorded limitations."""
    measurement = _measurement(exposure, outcome, facts, limits)
    if measurement.status == "ok":
        measurement = PairDimension(
            status="unknown", reason="the measurements have not been assessed for a mapped question"
        )
    missing = PairDimension(status="unknown", reason="no exploration denominator is recorded")
    if exploration_n and n <= exploration_n:
        missing = PairDimension(
            status="limited"
            if (exploration_n - n) / exploration_n >= limits.pair_missing_share_max
            else "ok",
            reason=f"{_lost_said(exploration_n, n, limits.min_cell)} exploration rows "
            "are not complete on the pair used in the lead",
        )
    copied = any(
        f.check_id in _RELATION_CHECKS and _touches(f, exposure, outcome) for f in facts.findings
    )
    return PairFitness(
        exposure=exposure,
        outcome=outcome,
        exploratory_lead_id=lead_id,
        timing=_timing(exposure, outcome, facts),
        measurement=measurement,
        sample_strength=PairDimension(
            status="unknown",
            reason=f"the lead used {n} exploration rows; confirmation fitness awaits a design",
        ),
        missing=missing,
        positivity=_positivity(exposure, outcome, facts, limits.min_cell),
        cluster=_cluster(exposure, outcome, facts, limits),
        generalisation=_generalisation(outcome, facts),
        claim_ceiling=DESCRIPTIVE if copied else ASSOCIATION,
    )
