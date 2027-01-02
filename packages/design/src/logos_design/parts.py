"""The outputs of the nine steps that are not the matrix, the validation or the rule: the estimand
(the estimand step), the variables (the variables step), the data strategy (the rows step), what
code does when an analysis cannot run (the analysis step) and the robustness checks with the rivals
(the robustness step). Each is built by code from the inputs and the researcher's decisions, so the
same inputs give the same parts; an agent may propose a decision, never a part."""

from __future__ import annotations

import math
import re
from collections.abc import Collection, Mapping, Sequence
from typing import Any

from logos_data.kinds import DOUBTS

from logos_design import dag as causal
from logos_design import decide, own
from logos_design.model import (
    Ceiling,
    Config,
    DagCheck,
    DataFacts,
    DataLimit,
    DataStrategy,
    Decisions,
    Diagnosis,
    Estimand,
    Fork,
    Groups,
    IfThen,
    Margin,
    OwnMethod,
    QuestionFacts,
    Received,
    Rival,
    RivalCheck,
    RowFilter,
    Validation,
    VariableRow,
)
from logos_design.standard import Standard, load

PREDICTIVE = ("predict", "compare_methods", "ablation", "forecast")
CLAIMS = {
    "describe": "descriptive",
    "compare_groups": "associational",
    "predict": "predictive",
    "compare_methods": "predictive",
    "ablation": "predictive",
    "forecast": "predictive",
    "cluster": "exploratory",
    "explore": "exploratory",
}


def _population_held(h: dict[str, Any], d: Decisions) -> set[tuple[str, str, Any]]:
    """The conditions of the question's population both groups of the plan hold: they select its
    rows and are no part of what the two groups compare."""
    if d.groups is None:
        return set()
    asked = (h.get("population") or {}).get("eligibility") or []
    both = {f.key() for f in d.groups.a} & {f.key() for f in d.groups.b}
    return both & {RowFilter.model_validate(f).key() for f in asked}


def _compared(h: dict[str, Any], d: Decisions) -> list[str]:
    """The columns the plan compares by: ``d.exposed`` without the conditions of the population."""
    if d.groups is None:
        return d.exposed
    held = _population_held(h, d)
    return [f.column for f in (*d.groups.a, *d.groups.b) if f.key() not in held]


#: before the passage of the source that the assistant reads as a random draw
DRAWN = "read from the source as drawn at random: "


def drawn(asked: str) -> str:
    """What a causal claim rests on, for a person to judge: the passage in what was asked."""
    quote = asked.partition(DRAWN)[2]
    return (
        (f"What is compared was {DRAWN}{quote}. If that is right" if quote else
         "That what is compared was drawn at random is the assistant's reading; no passage of the "
         "source is kept with this plan. If it is right")
        + ", a clear difference can be read as its effect, as far as the draw was kept and few "
        "outcomes are missing."
    )  # fmt: skip


def claim_of(question: QuestionFacts, d: Decisions) -> str:
    """The claim a plan makes: its type's, but causal when an effect question compares the
    groups, or the amounts, of a column read as drawn at random from its data source."""
    assigned = ((question.hypothesis or {}).get("asked") or {}).get("assigned") or {}
    compared = set(_compared(question.hypothesis or {}, d))
    if question.question_type == "compare_groups" and compared and compared <= set(assigned):
        return "causal"
    return CLAIMS[question.question_type]


_IF_THEN = {
    "predictive": (
        "fit_fails",
        "one_class",
        "metric_undefined",
        "over_budget",
        "outcome_missing",
        "fold_differences_skewed",
    ),
    "compare_groups": ("outcome_missing", "group_empty", "skewed_outcome", "unequal_spread"),
    "describe": ("outcome_missing",),
    "cluster": ("fit_fails", "over_budget"),
    "explore": (),
}
_ROLE_GROUND = {
    "confounder": "There before the exposure and not changed by it: it may cause both sides, so "
    "it is adjusted for.",
    "mediator": "The exposure can change it: adjusting would remove part of the difference you "
    "want to measure, so it is left out.",
    "collider": "The outcome changes it: adjusting would open a false path, so it is left out.",
    "late": "It came after the groups were set, so it cannot say why a row was in its group: left "
    "out.",
    "unclear": "Nobody could say whether it came before the groups, or whether they change it: "
    "held equal, with the comparison without it beside.",
}


def _filters(groups_side: list) -> str:
    return " and ".join(f.said() for f in groups_side)


def estimand(
    question: QuestionFacts,
    data: DataFacts,
    d: Decisions,
    matrix: list[Config],
    validation: Validation,
    level: str,
    s: Standard,
    adjust_for: list[str] | None = None,
) -> Estimand:
    """The estimand step. A comparison adjusted for confounders estimates the standardized
    difference: the difference the population would show if both groups had its own distribution of
    the adjusted columns (marginal standardization; Hernán & Robins 2020, ch. 13), not the crude
    one."""
    qtype = question.question_type
    outcome = d.outcome or data.outcome
    metric = d.primary_metric
    rules = data.constrained("split_by_group")
    single = [r for r in rules if isinstance(r.value, dict) and r.value.get("repeats") is False]
    units = sorted({c for r in rules if r not in single for c in r.columns})
    alike = "all of " * validation.group_together + ", ".join(units)
    unit = (
        f"one row; the rows that share {alike} are one independent unit, so the "
        "estimate weighs rows and its uncertainty is over the units"
        if units
        else f"one row, one unit: no two rows share {', '.join(single[0].columns)}"
        if single
        else "one row"
    )
    baseline = next((c for c in matrix if c.role == "baseline"), None)
    if qtype == "compare_groups" and d.groups is not None:
        g = d.groups
        exposure = f"{g.a_label} ({_filters(g.a)}) against {g.b_label} ({_filters(g.b)})"
        contrast = f"{g.a_label} minus {g.b_label}"
        what = (
            f"the share of rows where {outcome} is {data.positive_class}"
            if metric == "risk_difference"
            else f"the mean of {outcome}"
        )
        reads = f"with its {s.interval} interval"
        summary = f"The difference in {what} between the two groups, {reads}"
        if adjust_for:
            summary = (
                f"The difference in {what} between the two groups, standardized over "
                f"{', '.join(adjust_for)} (as if both groups had the population's distribution of "
                f"them), with its {s.interval} interval"
            )
    elif qtype == "compare_groups" and d.exposure is not None:
        what = (
            f"the share of rows where {outcome} is {data.positive_class}"
            if metric == "risk_difference"
            else f"the mean of {outcome}"
        )
        exposure = f"The amount of {d.exposure.column}"
        contrast = f"The change in {outcome} with {d.exposure.more()}"
        summary = f"The change in {what} with {d.exposure.more()}" + (
            " (the distance from the first to the third quarter of its values)"
            if d.exposure.step_from == "quarters" else ""
        ) + (f", {', '.join(adjust_for)} held equal" if adjust_for else "") + (
            f", with its {s.interval} interval"
        )  # fmt: skip
    elif qtype == "compare_groups" and (written := own.estimator(d)) is not None:
        exposure = f"The amount of {', '.join(written.columns) or 'the exposure'}"
        contrast = f"How {outcome} changes with it"
        summary = f"{written.label}, with its {s.interval} interval"
    elif d.feature_sets and any(c.columns for c in matrix):
        model = next(c.model for c in matrix if c.columns)
        shown: list[str] = []
        before: list[str] = []
        for f in d.feature_sets:
            added = [c for c in f.columns if c not in before]
            shown.append(f"{f.label} ({'+ ' if before else ''}{', '.join(added)})")
            before = f.columns
        exposure = f"The columns {model.replace('_', ' ')} reads: " + "; ".join(shown)
        contrast = (
            "Each set minus the one before it, on the same folds; the smallest minus the "
            "constant baseline"
        ) + ("; the largest minus the constant baseline" if d.full_against_baseline else "")
        summary = _folds_summary(metric, validation)
    elif qtype == "ablation":
        exposure = "Each component of the full pipeline, removed one at a time"
        contrast = "The pipeline without the component minus the full pipeline"
        summary = _folds_summary(metric, validation)
    elif qtype == "compare_methods":
        arms = [a.label if (a := own.arm(d, s, x)) else x for x in d.arms]
        exposure = "The arms compared: " + (", ".join(arms) if arms else "none chosen yet")
        contrast = "Each pair of arms, on the same folds"
        summary = _folds_summary(metric, validation)
    elif qtype in ("predict", "forecast"):
        compared = [c.model for c in matrix if c.role == "compared"]
        exposure = ("The models: " + ", ".join(compared)) if compared else "The models"
        contrast = f"Each model minus the baseline ({baseline.model})" if baseline else "None"
        summary = _folds_summary(metric, validation)
    elif qtype == "describe":
        exposure = "None: one estimate in the population"
        contrast = "None"
        what = (
            f"share of rows where {outcome} is {data.positive_class}"
            if metric == "proportion"
            else f"mean of {outcome}"
        )
        summary = f"The {what} in the population, with its {s.interval} interval"
    else:
        exposure = "None"
        contrast = "None"
        summary = "No population-level number: a pattern to test later"
    population = d.population or _population(data, d, level)
    if d.population and d.groups is not None and _rows_between(d.groups):
        # the rows between the two groups are left out: the population says so (live run v5)
        population = (
            f"{population.rstrip('.')}, only those in {d.groups.a_label} or {d.groups.b_label} "
            "(the rows between the two groups are left out)"
        )
    if missed := not_applied(question, d):
        population = f"{population.rstrip('.')} (this plan does not apply {missed})"
    # only the researcher's events: a row with no outcome recorded is missing data, handled by
    # the missing-data part, not an event after baseline that changes what is measured (ICH
    # E9 Revision 1)
    events = list(d.intercurrent)
    h = question.hypothesis or {}
    return Estimand(
        direction=h.get("direction"),
        prediction=h.get("prediction"),
        falsification=h.get("falsification"),
        answered_when=h.get("answered_when"),
        claim=claim_of(question, d),  # type: ignore[arg-type]
        population=population,
        unit=unit,
        exposure=exposure,
        contrast=contrast,
        outcome=outcome,
        measure=metric,
        summary=summary,
        intercurrent=events,
        level=level,  # type: ignore[arg-type]
    )


def _folds_summary(metric: str | None, v: Validation) -> str:
    """What one number answers, as its test reads it: a design that confirms on the sealed rows
    answers with the one difference there, and its folds only lead to it."""
    planned = (v.folds or v.origins or 1) * (v.repeats or 1)
    if v.sealed:
        return (
            f"The difference in {metric or 'the metric'} on the sealed rows, scored once by the "
            "models fitted on every development row, with a paired bootstrap interval. The "
            f"differences over the {planned} development folds are a lead read before it; the "
            "two are never combined"
        )
    return (
        f"The mean over {planned} test folds of the difference in {metric or 'the metric'}, with "
        "an interval corrected for overlapping training sets"
    )


def _read(data: DataFacts, level: str) -> int:
    """How many rows the answer is read on: the sealed ones to confirm, the others to explore."""
    if data.sealed is None or not data.sealed.rows:
        return data.rows
    left = data.sealed.exploration_rows
    explored = data.rows - data.sealed.rows if left is None else left
    return data.sealed.rows if level == "confirmation" else explored


def not_applied(question: QuestionFacts, d: Decisions) -> str:
    """The row conditions of the hypothesis's population this plan does not apply, as text. A plan
    selects rows by its two groups only: a condition both groups hold is applied, no other is."""
    h = question.hypothesis or {}
    held = _population_held(h, d)
    asked = map(RowFilter.model_validate, (h.get("population") or {}).get("eligibility") or [])
    return _filters([f for f in asked if f.key() not in held])


def _population(data: DataFacts, d: Decisions, level: str) -> str:
    read = _read(data, level)
    text = f"Every row of the clean data version ({data.rows} rows)"
    if read != data.rows:
        kind = "kept sealed" if level == "confirmation" else "open to explore"
        text = f"The {read} rows {kind} of the clean data version ({data.rows} rows)"
    if d.groups is not None:
        text += f" that belongs to {d.groups.a_label} or {d.groups.b_label}"
    return text + "."


def variables(
    data: DataFacts,
    d: Decisions,
    features: list[str],
    adjust_for: list[str],
    roles: dict[str, str],
    validation: Validation,
    left_out: Sequence[str] = (),
    beside: Sequence[str] = (),
) -> list[VariableRow]:
    outcome = d.outcome or data.outcome
    group_columns = set(d.exposed)
    answered = {a.column: a for a in d.variables}
    keys = set(validation.group_by) | set(validation.time_by)
    rows: list[VariableRow] = []
    for c in data.columns:
        name = c.name
        timing = (
            "after"
            if c.measured_after_outcome
            else "open"
            if c.timing_open
            else "before"
            if (name in answered and answered[name].before == "yes") or name in features
            else "after"
            if name in answered and answered[name].before == "no"
            else "unknown"
        )
        if name == outcome:
            row = VariableRow(
                column=name,
                use="outcome",
                timing=None,
                by="researcher" if d.outcome else "data_stage",
                ground="The outcome the question asks about.",
            )
        elif name in group_columns:
            row = VariableRow(
                column=name,
                use="group",
                timing=None,
                by="researcher",
                ground="Defines the two sides of the comparison.",
            )
        elif c.forbidden:
            row = VariableRow(
                column=name,
                use="excluded",
                timing=timing,
                by="data_stage",
                ground="Forbidden by the data stage: it would leak the outcome or may not be used.",
            )
        elif c.measured_after_outcome:
            row = VariableRow(
                column=name,
                use="excluded",
                timing="after",
                by="data_stage",
                ground="Measured after the outcome: as an input it would leak the answer.",
            )
        elif name in adjust_for:
            row = VariableRow(
                column=name,
                use="adjust",
                role=roles[name],
                timing=timing,
                by="researcher",
                ground=_ROLE_GROUND[roles[name]],
            )
        elif name in roles:
            row = VariableRow(
                column=name,
                use="excluded",
                role=roles[name],
                timing=timing,
                by="researcher",
                ground=_ROLE_GROUND.get(roles[name], "Left out."),
            )
        elif name in features:
            row = VariableRow(
                column=name,
                use="feature",
                timing=timing,
                by="researcher" if d.features else "standard",
                ground="Named by the researcher as an input."
                if d.features
                else "Used as an input of every model on the assumption that it is known before "
                "the outcome, which the data stage did not confirm."
                if c.timing_open
                else "Known before the outcome: used as an input of every model.",
            )
        elif name in left_out:
            row = VariableRow(
                column=name,
                use="excluded",
                timing=timing,
                by="data_stage",
                ground="The data stage did not confirm that it is known before the outcome: left "
                "out of the main models.",
            )
        elif name in keys:
            row = VariableRow(
                column=name,
                use="split_key",
                timing=timing,
                by="data_stage",
                ground="Keeps a unit's rows on one side of every split."
                if name in validation.group_by
                else "Orders the rows in time: the past trains, the future tests.",
            )
        elif name in beside:
            row = VariableRow(
                column=name,
                use="unused",
                timing=timing,
                by="researcher",
                ground="Read only by a comparison beside the main one: the main number does not "
                "take it into account.",
            )
        else:
            row = VariableRow(
                column=name,
                use="unused",
                timing=timing,
                by="standard",
                ground="An identifier, a weight or a column this question does not need."
                if c.role in ("id", "unit", "weight", "time")
                else "Not needed by this question.",
            )
        rows.append(row)
    return rows


def strategy(
    data: DataFacts,
    d: Decisions,
    ceil: Ceiling,
    level: str,
    validation: Validation,
    used: list[str],
) -> DataStrategy:
    if level == "confirmation" and ceil.basis == "sealed_part":
        part = "sealed_part"
    elif level == "confirmation":
        part = "blind_all_rows"
    elif data.sealed is not None and data.sealed.rows > 0:
        part = "exploration_rows"
    else:
        part = "all_rows"
    rows_used = _read(data, level) if part in ("sealed_part", "exploration_rows") else None
    looks = [
        f"The outcome was looked at with {', '.join(x.columns) or 'the whole table'} on "
        f"{'the sealed rows' if x.part == 'sealed' else 'the exploration rows' if x.part == 'exploration' else 'all rows'}."  # noqa: E501
        for x in data.looks
    ]
    relevant: list[DataLimit] = [
        x for x in data.limitations if not x.columns or set(x.columns) & set(used)
    ]
    return DataStrategy(
        rows_total=data.rows,
        rows_used=rows_used,
        part=part,  # type: ignore[arg-type]
        split=split_text(validation),
        looks=looks,
        limitations=relevant,
        known_before=d.known_before,
        declared=bool(d.known_before and d.known_before.strip()),
    )


def split_text(v: Validation) -> str:
    s = v.scheme
    if s == "repeated_kfold":
        return (
            f"{v.folds}-fold cross-validation repeated {v.repeats} times, stratified for a "
            "binary outcome"
        )
    if s == "group_kfold":
        return (
            f"{v.folds}-fold cross-validation by {', '.join(v.group_by)}: a unit stays on one side"
        )
    if s.startswith("rolling"):
        # with no time column, the data stage's rule to keep the order is the order of the file
        order = f"by {', '.join(v.time_by)}" if v.time_by else "of the rows in the file"
        text = f"{v.origins} rolling origins in time order {order}"
        if v.tuning != "none":
            text += (
                "; settings are tuned only on the rows before each origin, on inner splits in "
                "the same order, so no test row is seen before it is scored"
            )
        return text
    if s == "sealed_part":
        return "One estimate on the sealed rows, read once"
    if s == "none_blind":
        return "One estimate on all rows, read once, blind until the plan is locked"
    if s == "bootstrap_stability":
        return f"{v.resamples} bootstrap resamples for stability"
    if s == "exploration_part":
        return "The exploration rows only"
    return "One estimate on the rows of the population"


def if_then(
    question: QuestionFacts, data: DataFacts, s: Standard, own_estimator: bool = False,
    amount: bool = False,
) -> list[IfThen]:
    qtype = question.question_type
    kind = "predictive" if qtype in PREDICTIVE else qtype
    keys = list(_IF_THEN.get(kind, ()))
    if "one_class" in keys and data.outcome_kind != "binary":
        keys.remove("one_class")
    # they say on which interval of the platform's own method the conclusion is read: an estimator
    # written for the study brings its own, and one plan holds one rule
    if data.outcome_kind == "binary" or own_estimator or amount:
        keys = [k for k in keys if k not in ("skewed_outcome", "unequal_spread")]
    if amount:
        keys = [k for k in keys if k != "group_empty"]
    table = s.data.get("if_then", {})
    return [
        IfThen(id=k, signal=table[k]["signal"], action=table[k]["action"])
        for k in keys
        if k in table
    ]


#: the comparison with nothing held equal, shown beside an adjusted one
UNADJUSTED = "unadjusted"
#: the adjusted comparison with each number the groups follow finely held equal in narrow steps
IN_STEPS = "in_steps"
#: whether a relation with an amount is one straight line, read from the main run
STRAIGHT = "straight_line"
#: the models with the columns left out only because their timing is open; the main analysis
#: without the columns it reads whose timing is open
WITH_OPEN, WITHOUT_OPEN = "with_open_timing", "without_open_timing"
#: a comparison without the columns it holds equal though the group may change them
WITHOUT_DOUBT = "without_columns_in_doubt"
#: the platform's own method, run beside an estimator written for the study
PLATFORM_METHOD = "platform_method"
#: the main analysis on a column as it was recorded, before the data stage changed its unit on some
#: rows; followed by the column
AS_RECORDED = "as_recorded:"
#: the analyses the standard runs beside the main one, by the short title a person reads
SENSITIVITY = {
    "unweighted": "Without weights",
    "missing_handling_alternatives": "Missing values treated in other ways",
    "with_unclear_variables": "With the unclear columns held equal too",
    "robust_standard_errors": "Without assuming an equal spread",
    "no_tuning": "Models with their default settings",
    "other_seeds": "With other random draws",
    "unseen_seeds_recheck": "Run again with new random draws",
    "bayesian_correlated_t": "Read as chances instead of an interval",
    "other_scaling": "Columns put on one scale another way",
    "other_algorithm": "Another way to form the clusters",
    "other_origins": "Another number of starting dates",
    "other_window": "Another length of history to learn from",
}


def planned(d: Decisions) -> list[Fork]:
    """The secondary analyses the researcher locks with the plan, each carried out by the
    assistant as written (``PlannedAnalysis``)."""
    return [
        Fork(id=f"planned:{a.id}", name=a.name, change=a.what, why=a.why, source="researcher")
        for a in d.planned_analyses
    ]


def forks(
    sensitivity: list[str],
    data: DataFacts,
    d: Decisions,
    s: Standard,
    adjusted: Sequence[str] = (),
    own_estimator: bool = False,
    beside: Sequence[OwnMethod] = (),
    main: Sequence[str] = (),
    left_out: Sequence[str] = (),
    in_doubt: Sequence[str] = (),
    reads: Collection[str] = (),
) -> list[Fork]:
    """The analyses kept beside the main one. ``reads``: every column the main number reads
    (``main_reads``). ``main``: the predictors, or the columns held
    equal; ``left_out``: the predictors left out only because their timing is open; ``in_doubt``:
    the columns held equal though the group may change them."""
    off = {f.id: f.reason for f in d.forks_off}
    found: list[Fork] = []
    if own_estimator:
        found.append(
            Fork(
                id=PLATFORM_METHOD,
                name="The platform's own method",
                change="The same comparison computed by the platform's own method.",
                why="The main number comes from an estimator written for this study: whether the "
                "conclusion rests on that choice is shown beside it.",
                source="standard",
            )
        )
    if d.exposure is not None and d.groups is None:
        found.append(
            Fork(
                id=STRAIGHT,
                name="Is it a straight line?",
                change=f"The change with {d.exposure.more()} read apart below and above the middle "
                f"of {d.exposure.column}.",
                why="One number for every step is fair only where the relation is a straight line: "
                "where it clearly bends, the answer gives both parts.",
                source="standard",
            )
        )
    if adjusted:
        found.append(
            Fork(
                id=UNADJUSTED,
                name="Before adjustment",
                change="The same comparison with nothing held equal.",
                why=f"Shown beside the main result: how much holding {', '.join(adjusted)} equal "
                "changes it.",
                source="standard",
            )
        )
        if d.exposure is None:
            found.append(
                Fork(
                    id=IN_STEPS,
                    name="Compared in narrow steps",
                    change="The same comparison among rows in the same narrow step of each number "
                    "held equal that the groups follow more finely than a curve can.",
                    why="A curve bends three times at most: where the groups go up and down with a "
                    "column more often, what that column does could be left in the difference.",
                    source="standard",
                )
            )
    for m in beside:
        found.append(
            Fork(
                id=f"own:{m.id}",
                name=m.label,
                change="The same comparison computed this other way, written for this study.",
                why=m.why,
                source="design",
            )
        )
    off.pop(PLATFORM_METHOD, None)  # a method of one's own is always read beside the platform's
    for key in sensitivity:
        found.append(
            Fork(
                id=key,
                name=SENSITIVITY.get(key, key.replace("_", " ")),
                change=s.sensitivity_why(key),
                why="A reasonable alternative the platform runs beside the main one by default.",
                source="standard",
            )
        )
    if left_out:
        found.append(
            Fork(
                id=WITH_OPEN,
                name=f"With {', '.join(left_out)}",
                change=f"Repeat the main analysis with {', '.join(left_out)} read too.",
                why="Nobody confirmed that they are known before the outcome: if the models do "
                "better with them, that may be the outcome showing through.",
                source="limitation",
                check={"features": list(left_out)},
            )
        )
    open_ = [c.name for c in data.columns if c.timing_open and c.name in main]
    # one that leaves nothing to hold equal is the comparison before adjustment
    told = [set(), set(main)]
    for key, columns, doubt in (
        (WITHOUT_DOUBT, list(in_doubt), "Whether the group changes them is not certain"),
        (WITHOUT_OPEN, open_, "Nobody confirmed when they are measured"),
    ):
        if set(columns) in told:
            continue
        told.append(set(columns))
        found.append(
            Fork(
                id=key,
                name=f"Without {', '.join(columns)}",
                change=f"Repeat the main analysis without {', '.join(columns)}.",
                why=f"{doubt}: whether the conclusion rests on them is shown beside it.",
                source="limitation",
                check={"without": columns},
            )
        )
    for column in converted(data, reads):
        rows = " and ".join(c.said() for c in data.converted if c.column == column)
        found.append(
            Fork(
                id=AS_RECORDED + column,
                name=f"With {column} as it was recorded",
                change=f"Repeat the main analysis with {rows} in the unit they were recorded in.",
                why="Which rows were in another unit is a judgement: whether the conclusion rests "
                "on it is shown beside it.",
                source="data_stage",
                check={"as_recorded": column},
            )
        )
    return [
        f.model_copy(update={"kept": False, "reason_off": off[f.id]}) if f.id in off else f
        for f in found
    ]


def converted(data: DataFacts, reads: Collection[str]) -> list[str]:
    """The columns the main number reads whose unit the data stage changed on some rows."""
    return list(dict.fromkeys(c.column for c in data.converted if c.column in reads))


def _tried_as_recorded(limit: Any, data: DataFacts) -> dict[str, Any] | None:
    """The check of a doubt about the very rows a conversion changed: the values as recorded."""
    for column in dict.fromkeys(c.column for c in data.converted):
        past = [{(op, v) for op, v in ((">", c.above), ("<", c.below)) if v is not None}
                for c in data.converted if c.column == column]  # fmt: skip
        doubted = [{(f.op, f.value) for f in each if f.column == column}
                   for each in limit.rows or []]  # fmt: skip
        if doubted and all(any(p <= each for p in past) for each in doubted):
            return {"kind": "model", "arm": AS_RECORDED + column}
    return None


def not_in_main(d: Decisions, beside: Sequence[str]) -> str | None:
    """What the main number does not take into account, in a sentence for the person; None when
    it reads every column the plan names and, in a comparison, holds one equal at least."""
    main = own.estimator(d)
    if beside:
        said = (f"Only beside the main comparison: {', '.join(beside)}. The main number does not "
                "take this into account")  # fmt: skip
        if not d.exposed or {v.column for v in d.variables}.issuperset(beside):
            return f"{said}."
    elif not decide.held(d) and not (main and main.columns):
        said = "The main comparison holds no column equal"
    else:
        return None
    drew, what = ("made the groups", "groups") if d.groups else ("set the amount", "rows")
    return (f"{said}: unless a draw {drew}, how the {what} already differed at the start stays in "
            "the main number and can look like an effect.")  # fmt: skip


#: a check that names a finding by its id
GONE = re.compile(r"(error_left-)?finding-\w+")


def _rival_check(
    check: dict[str, Any], names: set[str], arms: frozenset[str] = frozenset()
) -> tuple[str, str, str] | None:
    """(the fork's name, its change, how it tells the rival apart) for a check the data can run.
    ``names``: the columns a check may read (not forbidden, not known only after the outcome)."""
    kind = check.get("kind")
    column = check.get("column")
    if kind == "adjust_for" and column in names:
        return (
            f"Also holding {column} equal",
            f"Repeat the main analysis with {column} added to the adjustment.",
            f"If the difference shrinks once {column} is held equal, the rival explains it.",
        )
    if kind == "restrict" and isinstance(check.get("filter"), dict):
        f = check["filter"]
        if f.get("column") in names:
            rows = f"the rows where {RowFilter.model_validate(f).said()}"
            return (
                f"Only {rows}",
                f"Repeat the main analysis on {rows}.",
                "If the difference holds where the rival cannot act, the rival does not explain "
                "it.",
            )
    if kind == "model" and check.get("arm") in arms:
        arm = check["arm"]
        if arm.startswith(AS_RECORDED):
            column = arm.removeprefix(AS_RECORDED)
            return "", "", (f"The main analysis runs again with {column} as it was recorded: "
                            "both numbers are told.")  # fmt: skip
        if arm.startswith(own.PREFIX):
            way = arm.removeprefix(own.PREFIX)
            return "", "", f"The way {way} runs beside the main analysis: both numbers are told."
        return (
            "",
            "",
            f"{arm.split(':')[-1].replace('_', ' ')} runs in the matrix on the same folds: if it "
            "does as well, the rival explains the result.",
        )
    if kind == "negative_control_outcome" and column in names:
        return (
            f"With {column} as the outcome",
            f"Repeat the main analysis with {column} as the outcome: no difference is expected.",
            f"A difference on {column}, which the exposure cannot change, points to the rival.",
        )
    return None


def compared(
    matrix: Sequence[Any], d: Decisions, data: DataFacts, reads: Collection[str]
) -> list[str]:
    """What a check may name as another model: the arms of the matrix, the design's own methods
    that run beside the main one, and the columns read as they were recorded."""
    arms = [x for c in matrix for x in (c.model, c.arm, f"model:{c.model}") if x]
    recorded = [AS_RECORDED + c for c in converted(data, reads)]
    return arms + [own.PREFIX + m.id for m in own.beside(d)] + recorded


def main_reads(
    data: DataFacts, d: Decisions, features: Sequence[str], adjusted: Sequence[str]
) -> set[str]:
    """The columns the main number reads: a doubt about another one cannot change it."""
    mine = own.estimator(d)
    more = mine.columns if mine else []
    return {c for c in (d.outcome or data.outcome, *d.exposed, *features, *adjusted, *more) if c}


def rivals(
    question: QuestionFacts,
    data: DataFacts,
    arms: list[str] | None = None,
    checks: Sequence[RivalCheck] = (),
    adjusted: Sequence[str] = (),
    *,
    reads: Collection[str] = (),
    left_out: Mapping[str, Sequence[int]] = {},
    in_doubt: Mapping[str, Mapping[str, Sequence[int]]] = {},
    main: Collection[str] = (),
) -> tuple[list[Rival], list[Fork]]:
    """The rivals, and a robustness check for each one the data can tell apart; with them each
    doubt the data stage handed on about a column the main number ``reads``.
    ``left_out``: the rows each filter takes away, of how many, ``in_doubt``: the same
    among the rows each doubt is about (``fill.Aggregates``). Explanations told apart by one same
    analysis share it: it is run, and counts, once. ``arms``: the
    arms of the plan's matrix, which tell apart a rival that is another model. ``checks``: how
    the design tells a rival apart, over what the question stage said of it. ``adjusted``: the
    columns the main analysis already holds equal. ``main``: the outcome and what it is compared
    by, which a check cannot hold equal nor read in the outcome's place."""
    # a check may not read a column known after the outcome or a forbidden one: adjusting for an
    # outcome's descendant, or restricting on it, cannot tell a rival apart (Kapoor & Narayanan
    # 2023; Tennant et al. 2021). One whose time is still open may be read: the plan says it is
    # open. A negative control outcome is read as an outcome, so it only needs to exist.
    names = {c.name for c in data.columns if not (c.forbidden or c.measured_after_outcome)}
    outcomes = {c.name for c in data.columns}
    specs = (question.hypothesis or {}).get("rivals") or [
        {"statement": r, "check": {"kind": "none"}} for r in question.rivals
    ]
    specs = [dict(s) for s in specs]
    asked = {c.rival.strip() for c in checks}
    specs += [
        {"id": x.id, "statement": x.text, "doubt": True, "check": _tried_as_recorded(x, data)}
        for x in data.limitations if x.kind in DOUBTS
        and (not x.columns or set(x.columns) & set(reads) or x.id in asked)
    ]  # fmt: skip
    taken: set[int] = set()  # the explanations a check of the design was already given to
    for c in checks:
        same = (s for s in specs if c.rival.strip() in (s.get("id"), str(s["statement"]).strip()))
        spec = next(same, None)
        if spec is None and GONE.fullmatch(c.rival.strip()):
            continue  # settled in the data version the plan now reads
        if spec is None:  # an explanation the design thought of joins those of the question
            specs.append(spec := {"statement": c.rival.strip()})
        elif id(spec) in taken:  # a second check of one explanation stands beside the first
            specs.append(spec := {**spec})
        taken.add(id(spec))
        spec["check"] = c.model_dump(mode="json", exclude={"rival", "why_not"})
        spec["why_not"] = c.why_not or spec.get("why_not")
    found: list[Rival] = []
    forks: list[Fork] = []
    by_check: dict[tuple, str] = {}
    told: dict[str, set[str]] = {}
    number, used = 0, set()  # a doubt takes no number: the others keep theirs when one comes
    for spec in specs:
        if spec.get("doubt"):
            fork_id = f"rival:{spec['id']}"
            fork_id += f":{n}" if (n := sum(u.startswith(fork_id) for u in used)) else ""
        else:
            fork_id = f"rival:{(number := number + 1)}"
        used.add(fork_id)
        statement = str(spec.get("statement") or "").strip()
        if not statement:
            continue
        check = spec.get("check") or {}
        allowed = outcomes if check.get("kind") == "negative_control_outcome" else names
        itself = check.get("kind") != "restrict" and check.get("column") in main
        made = None if itself else _rival_check(check, allowed, frozenset(arms or []))
        rows = RowFilter.model_validate(check["filter"]) if (
            made and check["kind"] == "restrict") else None  # fmt: skip
        away = left_out.get(rows.model_dump_json()) if rows else None
        # the rows in doubt themselves: of this doubt, or of any on the column the check reads
        about = [
            x.id for x in data.limitations if x.kind in DOUBTS and rows
            and (x.id == spec["id"] if spec.get("doubt") else rows.column in x.columns)
        ]  # fmt: skip
        counts = [n for x in about if (n := in_doubt.get(x, {}).get(rows.model_dump_json()))]
        # of two doubts on the column, no one count says which rows it is about
        doubted = counts[0] if len(counts) == 1 and counts[0][1] else None
        missed = bool(spec.get("doubt") and doubted and not doubted[0])
        if away and away[0] in (0, away[1]) or missed:
            made = None
        if made and check["kind"] == "adjust_for" and check["column"] in adjusted:
            made = ("", "", f"The main analysis already holds {check['column']} equal: its result "
                            "is read with this explanation taken out.")  # fmt: skip
        named = {"id": spec.get("id") or None, "why_not": spec.get("why_not") or None}
        if made is None:
            late = check.get("column") or (check.get("filter") or {}).get("column")
            refused = check.get("kind") not in (None, "none", "model") and late in outcomes
            found.append(
                Rival(
                    statement=statement,
                    testable=False,
                    how=f"The check keeps all of the {doubted[1]:,} open rows in doubt, so it does "
                    "not try this doubt. Take them out, or say why not."
                    if missed
                    else f"{'No' if away[0] else 'Every'} row with an outcome is one where "
                    f"{rows.said()}: the check leaves out {'all' if away[0] else 'none'} of them, "
                    "so it tries nothing. Choose one that does, or say why not."
                    if away
                    else f"{late} is what the main comparison itself is about: a check with it "
                    "tells nothing apart. Name another column, or say why not."
                    if itself
                    else f"The check reads {late}, which is known after the outcome or "
                    "forbidden: it cannot tell the rival apart. Stated as a limit."
                    if refused
                    else f"The model {check.get('arm')} is not in the matrix, nor a way of your "
                    "own ``beside`` the main one: add it, or say why not."
                    if check.get("kind") == "model"
                    else f"The data have no column {late} for its check: name one they have, "
                    "or say why not."
                    if late and late not in names
                    else "No check of this plan tells it apart from the hypothesis: stated as a "
                    "limit.",
                    **named,
                )
            )
            continue
        name, change, how = made
        if away:
            on = f", {doubted[0]:,} of the {doubted[1]:,} in doubt among them" if doubted else ""
            how = f"It leaves out {away[0]:,} of {away[1]:,} open rows with an outcome{on}. {how}"
        same = None
        if change:
            asks = (check["kind"], rows.key() if rows else check.get("column"))
            fork_id = by_check.setdefault(asks, fork_id)
            same = next((f for f in forks if f.id == fork_id), None)
        if same and statement not in told[fork_id]:
            forks[forks.index(same)] = same.model_copy(
                update={"why": f"{same.why.rstrip('.')}; and: {statement}"})  # fmt: skip
        told.setdefault(fork_id, set()).add(statement)
        arm = str(check.get("arm") or "")
        by = arm if check["kind"] == "model" and arm.startswith((own.PREFIX, AS_RECORDED)) else None
        found.append(Rival(statement=statement, testable=True, how=how, leaves_out=away,
                           in_doubt=doubted, fork=fork_id if change else by, **named))  # fmt: skip
        if not change or same:
            continue
        forks.append(
            Fork(
                id=fork_id,
                name=name,
                change=change,
                why=f"Tells the rival apart: {statement}",
                source="rival",
                check={"adjust_for": check["column"]}
                if check["kind"] == "adjust_for"
                else {"restrict": check["filter"]}
                if check["kind"] == "restrict"
                else None,
            )
        )
    return found, forks


#: the claim a design makes, for each family of question the question stage names
_FAMILY_CLAIMS = {
    "describe": "descriptive", "monitor": "descriptive", "measure": "descriptive",
    "explore": "exploratory", "structure": "exploratory", "compare": "associational",
    "associate": "associational", "effect": "associational", "predict": "predictive",
}  # fmt: skip
#: the direction of the question stage in the words of the design input
_DIRECTIONS = {"> 0": "increase", "< 0": "decrease", "!= 0": "differ", "≈ 0": "no_difference",
               "< size": "below_size", "> -size": "above_minus_size"}  # fmt: skip
#: the limit of a design whose question did not hand on what it asked (an input made before)
NOT_READ = "the plan was not read against the question: its input holds no copy of what was asked"


def _words(text: Any) -> str:
    """A text as it reads: case, spacing and the closing stop do not change what it says."""
    return " ".join(str(text or "").lower().split()).rstrip(" .;")


def _asked_groups(h: dict[str, Any]) -> list[list[RowFilter]]:
    """The two groups of the question's input; empty when it has none."""
    asked = (h.get("contrast") or {}).get("groups") or {}
    if not asked.get("a") or not asked.get("b"):
        return []
    return [[RowFilter.model_validate(f) for f in asked[side]] for side in "ab"]


def _sides(h: dict[str, Any], d: Decisions) -> tuple[list[set], list[set]] | None:
    """The two groups of the question's input and those of the plan, each as what its filters
    keep; None when either has none."""
    asked, held = _asked_groups(h), _population_held(h, d)
    if d.groups is None or not asked:
        return None
    pairs = asked, [d.groups.a, d.groups.b]
    return tuple([{f.key() for f in side} - held for side in pair] for pair in pairs)  # type: ignore[return-value]


def as_asked(question: QuestionFacts, d: Decisions) -> Decisions:
    """The decisions with the question's two groups in the question's order: the rule reads the
    first minus the second, so groups turned round gave the answer the other sign."""
    sides, g = _sides(question.hypothesis or {}, d), d.groups
    if g is None or sides is None or sides[0] == sides[1] or sides[0] != sides[1][::-1]:
        return d
    turned = {"a": g.b, "b": g.a, "a_label": g.b_label, "b_label": g.a_label}
    return d.model_copy(update={"groups": g.model_copy(update=turned)})


def _comparison(h: dict[str, Any], d: Decisions) -> tuple[str, str, str | None]:
    """(state, what was asked, what the plan holds) of what is compared: its columns by name
    (``asked``, copied by code), then its groups by their values, written in the question's order
    (``as_asked``). ``stated`` when there is nothing to compare."""
    words = str((h.get("asked") or {}).get("contrast") or "")
    text = (h.get("contrast") or {}).get("text")
    named, planned = set((h.get("asked") or {}).get("compared") or []), set(_compared(h, d))
    # the question may name the column of a condition both its own groups hold
    if named and planned and not planned <= named <= set(d.exposed):
        asked = f"{words} (by {', '.join(sorted(named))})".strip()
        return "changed", asked, f"by {', '.join(sorted(planned))}"
    sides = _sides(h, d)
    if sides is not None and sides[0] != sides[1]:
        pairs = _asked_groups(h), [d.groups.a, d.groups.b]  # type: ignore[union-attr]
        asked, plan = (" against ".join(map(_filters, pair)) for pair in pairs)
        return "changed", asked, plan
    return "kept" if sides is not None or (named and planned) else "stated", words, text


#: a share written as so many in every hundred
IN_HUNDREDS = re.compile(
    r"%|per ?cent|percentage|\b(?:per|in|of) (?:every )?(?:100|hundred)\b", re.I
)


def in_hundreds(size: float, unit: str | None, planned: float | None, metric: str | None) -> bool:
    """Whether the plan holds the size as a share of what the question says in every hundred: 3
    points of attendance and 0.03 of it are one size, and nobody is asked to approve that."""
    if metric != "risk_difference" or planned is None or not IN_HUNDREDS.search(unit or ""):
        return False
    return math.isclose(planned * 100, size)


def same_unit(unit: str | None, metric: str | None, outcome_unit: str | None = None) -> bool | None:
    """Whether a size in ``unit`` is in what the plan measures: its metric, or for a difference of
    averages the outcome's own unit, as written. False in another metric of the standard; None
    where only words are left to compare (cents and dollars, a share of clients)."""
    own_unit = outcome_unit if metric == "mean_difference" else None
    if unit and _words(unit) in {_words(x) for x in (metric, own_unit) if x}:
        return True
    known = load().data["metrics"]["higher_is_better"]
    return False if unit in known and metric is not None else None


#: why the main comparison does not hold a column equal, by the role its answers give it
_NOT_HELD = {
    "mediator": "the groups may have changed it",
    "collider": "the outcome changes it",
    "late": "it came after the groups were set",
}


def _confounder(name: str, h: dict[str, Any], d: Decisions) -> tuple[str, str]:
    """What the main comparison does with a confounder the question names: read off what it
    computes, never off a text that names it."""
    role = decide.roles(d).get(name, "")
    if name in decide.held(d):
        if own.estimator(d) is not None:
            return "stated", "given to the plan's own method, whose code says if it is held equal"
        return "kept", "held equal" + (", its timing still open" if role == "unclear" else "")
    if why := _NOT_HELD.get(role):
        return "limit", f"not held equal: {why}"
    unseen = {c.get("name") for c in h.get("confounders") or [] if c.get("measured") is False}
    if name in unseen:
        return "limit", "not held equal: these data do not hold it"
    if any(c.kind == "adjust_for" and c.column == name for c in d.rival_checks):
        return "changed", "held equal beside the main comparison only"
    return "changed", "not held equal, and nothing says why"


def received(
    question: QuestionFacts,
    d: Decisions,
    found: list[Rival],
    level: str | None = None,
    *,
    level_asked: str | None = None,
    level_by: str = "researcher",
) -> list[Received]:
    """What the question stage asked for, each with what the plan does with it. ``found``: the
    rivals as the robustness step accounts for them; ``level``: the level the plan reaches. Empty
    for a question typed in by hand. What the question stage handed on itself (``asked``, copied
    by code) is read first: a design field filled in otherwise is a change of meaning. An input with
    no such copy still asked for a level (``level_asked``): a confirmation not reached is said."""
    h = question.hypothesis or {}
    asked = h.get("asked") or {}
    out: list[Received] = []

    def say(kind: str, asked: str, state: str, plan: str | None = None) -> None:
        out.append(Received(kind=kind, asked=asked, state=state, plan=plan))  # type: ignore[arg-type]

    if h and not asked and not question.external:
        # an input made before the question handed on what it asked: said, never silent
        say("question", "what the question stage asked", "limit", NOT_READ)

    column = (h.get("outcome") or {}).get("column")
    named = [c.strip() for c in (asked.get("outcome") or "").split(",") if c.strip()]
    if column or named:
        now = d.outcome or column
        wanted = column or named[0]
        kept = now == wanted and (not named or now in named)
        say("outcome", asked.get("outcome") or wanted, "kept" if kept else "changed", now)
    if (family := asked.get("claim_kind")) in _FAMILY_CLAIMS:
        claim = claim_of(question, d)
        wanted = "causal" if asked.get("assigned") else _FAMILY_CLAIMS[family]
        state = "kept" if claim == wanted else "changed"
        if (wanted, claim) == ("causal", "associational"):
            state = "limit"  # another column than the assigned one: the plan claims less
        quotes = dict.fromkeys((asked.get("assigned") or {}).values())
        source = f", {DRAWN}“{'”, “'.join(quotes)}”" if quotes else ""
        say("claim", f"{family} ({wanted}){source}", state,
            f"{question.question_type.replace('_', ' ')} ({claim})")  # fmt: skip
    if asked.get("ceiling") == "explore" and (level or d.level) == "confirmation":
        say("claim", "The question allows an exploration at most.", "limit")
    if (sign := asked.get("direction")) in _DIRECTIONS:
        plan = h.get("direction") or "none"
        state = "kept" if plan == _DIRECTIONS[sign] else "changed"
        say("direction", f"{sign} ({_DIRECTIONS[sign]})", state, plan.replace("_", " "))
    rows = asked.get("confirm_on")
    confirm = rows == "unseen rows" or (
        asked.get("level") == "confirmatory" and rows != "new data or a replication"
    )
    lead = not confirm and (rows or asked.get("level") == "exploratory")
    if lead and (level or d.level) == "confirmation":
        say("rows", rows or "an exploration", "changed", "a confirmation on the sealed rows")
    elif confirm:
        rows = rows or "a confirmation"
        if d.level != "confirmation":
            say("rows", rows, "changed", "an exploration on the development rows")
        elif level is not None and level != "confirmation":
            say("rows", rows, "limit", "these data allow an exploration only")
        else:
            say("rows", rows, "kept", "a confirmation on the sealed rows")
    elif rows == "new data or a replication":
        say("rows", rows, "limit", "no row of these data: an exploration here")
    elif rows:
        say("rows", rows, "kept", d.level)
    elif h and level_asked == "confirmation" and (level or d.level) != "confirmation":
        if level_by == "researcher":
            say("rows", "a confirmation", "changed", "an exploration, as the researcher chose")
        else:
            say("rows", "a confirmation", "limit", "an exploration, which nobody chose")
    if words := asked.get("answered_when"):
        say("answered_when", words, "stated", h.get("answered_when"))
    if words := asked.get("population"):
        given = d.population or (h.get("population") or {}).get("text")
        say("population", words, "kept" if given == words else "stated", given)
    if missed := not_applied(question, d):
        say("population", missed, "limit", "not applied: no row is left out by it")
    state, words, plan = _comparison(h, d)
    if words and (state == "changed" or asked.get("contrast")):
        say("contrast", words, state, plan)
    for name in asked.get("confounders") or []:
        if question.question_type == "compare_groups":
            say("confounder", name, *_confounder(name, h, d))
        else:
            say("confounder", name, "stated")
    contrast = h.get("contrast") or {}
    if contrast.get("kind") == "feature_sets":
        planned = {frozenset(f.columns): f.label for f in d.feature_sets}
        for s in contrast.get("sets") or []:
            label = planned.get(frozenset(s["columns"]))
            named_set = f"{s['label']} ({', '.join(s['columns'])})"
            say("comparison", named_set, "kept" if label else "changed", label)
        say("baseline", "constant", "kept" if d.full_against_baseline else "changed")
    # the size the question stage set comes first: the input's suggestion may be filled otherwise
    size = asked.get("sesoi")
    if size is None:
        size = (h.get("sesoi_suggestion") or {}).get("value")
    if size is not None:
        named, unit = size, asked.get("sesoi_unit") if asked.get("sesoi") else None
        of = h.get("outcome") or {}
        theirs = d.outcome in (None, of.get("column"))  # of another outcome it says nothing
        outcome_unit = of.get("unit") if theirs else None
        own_unit = unit if theirs and asked.get("sesoi_as_recorded") else outcome_unit
        same = same_unit(unit, d.primary_metric, own_unit)
        if same is None and in_hundreds(size, unit, d.sesoi, d.primary_metric):
            size, same = d.sesoi, True
        state, plan = "undecided", None
        if d.sesoi is not None:
            state = "changed" if d.sesoi != size or same is False else "kept" if same else "stated"
            read = outcome_unit if d.primary_metric == "mean_difference" else None
            plan = f"{d.sesoi:g}" + (
                f" {read or d.primary_metric or ''}".rstrip()
                if same is not True and (unit or state == "stated") else ""
            )
        say("size", f"{named:g} {unit or ''}".rstrip(), state, plan)
    for r in found if h else []:
        say("rival", r.statement, "kept" if r.testable else "limit", r.why_not or r.how)
    # a rival handed on that the plan no longer names is told, never lost in silence
    named_rivals = {_words(r.statement) for r in found}
    for statement in asked.get("rivals") or []:
        if _words(statement) not in named_rivals:
            say("rival", statement, "changed", "not in the plan")
    test = h.get("test") or {}
    words = {**test, "refutes": h.get("falsification")}
    for kind in ("quantity", "supports", "refutes", "undecided", "decision"):
        if words.get(kind):
            say(kind, words[kind], "stated")
    return out


def dag_check(
    question: QuestionFacts,
    d: Decisions,
    outcome: str | None,
    adjust_for: list[str],
    data: DataFacts,
) -> DagCheck | None:
    """The adjustment set against the hypothesis's diagram, for a comparison of groups."""
    h = question.hypothesis or {}
    diagram = d.diagram.model_dump() if d.diagram else h.get("diagram")
    if not diagram or question.question_type != "compare_groups" or not d.exposed or not outcome:
        return None
    exposure = (d.compared or d.exposed)[0]
    measured = {c.name for c in data.columns}
    named = [c["name"] for c in h.get("confounders") or []]
    nodes = {n.get("name") for n in diagram.get("nodes", []) if isinstance(n, dict)}
    problems = causal.dag_problems(diagram, exposure, outcome, measured)
    warnings: list[str] = []
    if not problems:
        problems, hidden = causal.backdoor_problems(
            diagram,
            exposure,
            outcome,
            [c for c in adjust_for if c in nodes] or [],
            confounders=named,
        )
        if hidden:
            warnings.append(
                f"Not measured, so nothing here holds it equal: {', '.join(hidden)}. The "
                "difference may come from it."
            )
        missing = [c for c in adjust_for if c not in nodes]
        if missing:
            warnings.append(
                f"Adjusted for but not drawn in the diagram: {', '.join(missing)}. Draw them, or "
                "leave them out of the adjustment."
            )
        warnings += causal.instrument_warnings(diagram, exposure, outcome, adjust_for)
    return DagCheck(
        exposure=exposure,
        outcome=outcome,
        adjustment=list(adjust_for),
        problems=problems,
        warnings=warnings,
        valid=not problems,
    )


def margins(
    question: QuestionFacts, d: Decisions, metric: str | None, found: Diagnosis | None
) -> list[Margin]:
    """Every smallest difference considered, with where it comes from (Lakens, Scheel & Isager
    2018): published effects on this metric, the suggestion of the hypothesis stage, the
    researcher's, and the smallest effect the design detects."""
    h = question.hypothesis or {}
    out: list[Margin] = []
    for e in [*(h.get("prior_evidence") or []), *(x.model_dump() for x in d.prior_evidence)]:
        if metric and str(e.get("metric")) != metric:
            continue
        for kind, key in (("literature_low", "low"), ("literature_high", "high")):
            value = e.get(key)
            if isinstance(value, int | float) and value > 0:
                out.append(Margin(value=float(value), kind=kind, source=str(e.get("source"))))  # type: ignore[arg-type]
    suggested = h.get("sesoi_suggestion")
    if suggested:
        out.append(
            Margin(
                value=float(suggested["value"]),
                kind="suggested",
                source=f"{suggested['basis']}: {suggested['source']}",
            )
        )
    if d.sesoi is not None:
        out.append(
            Margin(
                value=d.sesoi,
                kind="researcher",
                source=f"{d.sesoi_basis or 'basis not stated'}: {d.sesoi_source or ''}".strip(": "),
            )
        )
    if found is not None and found.detectable is not None:
        out.append(
            Margin(
                value=found.detectable,
                kind="detectable",
                source="The smallest effect this design finds 80% of the time (the power step)",
            )
        )
    return out


def _interval(f) -> tuple[float, bool, float, bool] | None:
    """A numeric filter as an interval: (low, low included, high, high included)."""
    if isinstance(f.value, bool) or not isinstance(f.value, int | float):
        return None
    v = float(f.value)
    return {
        ">=": (v, True, math.inf, False),
        ">": (v, False, math.inf, False),
        "<=": (-math.inf, False, v, True),
        "<": (-math.inf, False, v, False),
        "==": (v, True, v, True),
    }.get(f.op)


def _rows_between(groups: Groups) -> bool:
    """Whether the two groups are apart on one column of numbers and leave some of its rows out:
    those between them (``= 0`` against ``> 15``) or beyond them."""
    if len(groups.a) != 1 or len(groups.b) != 1 or groups.a[0].column != groups.b[0].column:
        return False
    a, b = _interval(groups.a[0]), _interval(groups.b[0])
    if a is None or b is None:
        return False
    (low, _, end, end_in), (start, start_in, high, _) = (
        (b, a) if a[0] > b[0] or a[2] > b[2] else (a, b)
    )
    if end != start:
        return end < start
    if end_in == start_in:  # both hold the value, or neither does: it is the row between
        return not end_in
    return low > -math.inf or high < math.inf
