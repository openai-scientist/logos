"""Check the researcher's decisions and derive the role of each variable.

Every check returns ``Problem`` items, each with its code, instead of raising, so the
screen can show them all at once. Code never fills a decision: a missing one is a problem."""

from __future__ import annotations

from logos_design import own
from logos_design.model import DataFacts, Decisions, QuestionFacts, Role, VariableAnswer
from logos_design.problems import Problem
from logos_design.standard import Standard

#: The question types whose main relation runs to an outcome.
NEEDS_OUTCOME = ("compare_groups", "predict", "compare_methods", "ablation", "forecast")


#: what is held equal, as the assistant and the reviewer read it
HELD_EQUAL = (
    "A column named in `variables` is held equal in the main number, unless the answers say it "
    "came after the groups were set, or that the group or the outcome changes it; one whose time "
    "you cannot tell is 'unknown', not 'no'. Leaving a column out can bend the answer, and so can "
    "holding it: one in doubt stays held, with the comparison without it beside and the doubt "
    "written as a limitation. A column that only a comparison beside the main one holds does not "
    "reach the main number. `balance` says how unlike the groups are on each column, held or not: "
    "it shows what to weigh and asks for nothing by itself. One the groups changed is never held, "
    "however unlike they are on it, and many columns on few rows make the fit unstable."
)


def role_of(answer: VariableAnswer) -> Role:
    """The role from the plain answers: a variable the outcome changes is a collider; one the
    group changes is on the path (mediator); one that came after the groups were set is late; one
    that came before and the group cannot change is a confounder; anything else is unclear."""
    if answer.changed_by_outcome == "yes":
        return "collider"
    if answer.changed_by_exposure == "yes":
        return "mediator"
    if answer.before == "no":
        return "late"
    if answer.before == "yes" and answer.changed_by_exposure == "no":
        return "confounder"
    return "unclear"


def roles(decisions: Decisions) -> dict[str, Role]:
    """The role of each column answered for. One the two sides differ on is what is compared: it
    is never held equal too."""
    return {a.column: role_of(a) for a in decisions.variables if a.column not in decisions.compared}


def held(decisions: Decisions) -> list[str]:
    """The columns the main comparison holds equal: every one answered for, unless the answers say
    it came after the groups were set, or that the group or the outcome changes it."""
    return [c for c, role in roles(decisions).items() if role in ("confounder", "unclear")]


def own_column_problems(data: DataFacts, decisions: Decisions) -> list[Problem]:
    """A way of comparing written for this study may read the name of the unit, to keep the rows of
    one together; no other forbidden column."""
    leaking = data.leaking()
    return [
        p
        for written in own.estimators(decisions)
        for column in written.columns
        if data.column(column) is None or column in leaking
        for p in _usable(data, column, "own_methods")
    ]


def _usable(data: DataFacts, column: str, field: str) -> list[Problem]:
    found = data.column(column)
    if found is None:
        return [
            Problem(
                code="COLUMN_UNKNOWN", field=field, message=f"{column} is not a column of the data."
            )
        ]
    if found.forbidden:
        return [
            Problem(
                code="COLUMN_FORBIDDEN",
                field=field,
                message=f"{column} is a forbidden column in the data handoff (known only after "
                "the outcome, or excluded by the data stage).",
            )
        ]
    if found.measured_after_outcome:
        return [
            Problem(
                code="COLUMN_FORBIDDEN",
                field=field,
                message=f"{column} is measured after the outcome: using it would leak the answer.",
            )
        ]
    return []


def metric_problems(
    question: QuestionFacts, data: DataFacts, decisions: Decisions, standard: Standard
) -> list[Problem]:
    qtype = question.question_type
    metric = decisions.primary_metric
    if metric is None:
        return [
            Problem(
                code="DECISION_INVALID",
                field="primary_metric",
                message="No measure of this outcome is offered for this question yet.",
            )
        ]
    offered, locked = offered_metrics(qtype, data, standard, decisions)
    if metric in locked:
        return [Problem(code="CHOICE_NOT_ALLOWED", field="primary_metric", message=locked[metric])]
    if metric not in offered:
        return [
            Problem(
                code="CHOICE_NOT_ALLOWED",
                field="primary_metric",
                message=f"{metric} is not offered for this question; choose one of "
                f"{', '.join(offered)}"
                + (", or write your own (design_own_method)." if qtype in own.SCORED else "."),
            )
        ]
    return []


def offered_metrics(
    qtype: str, data: DataFacts, standard: Standard, decisions: Decisions | None = None
) -> tuple[list[str], dict[str, str]]:
    """The primary metrics offered for this question and data, with those written for the study
    first, and those locked with why."""
    kind = data.outcome_kind
    mine = list(own.metrics(decisions)) if decisions and qtype in own.SCORED else []
    if qtype == "compare_groups":
        table = standard.metrics("compare_groups")
        return list(table.get(kind, [])), dict(table.get("locked", {}))
    if qtype == "describe":
        return list(standard.metrics("describe").get(kind, [])), {}
    if qtype == "cluster":
        return list(standard.metrics("cluster")["offered"]), {}
    if qtype == "forecast":
        return [*mine, *standard.metrics("forecast")["offered"]], {}
    if qtype in ("predict", "compare_methods", "ablation") and kind in ("binary", "continuous"):
        table = standard.metrics(kind)
        return [*mine, *table["offered"]], dict(table.get("locked", {}))
    return [], {}


def check(
    question: QuestionFacts, data: DataFacts, decisions: Decisions, standard: Standard
) -> list[Problem]:
    """Every problem of the decisions as they stand."""
    qtype = question.question_type
    problems: list[Problem] = own.plan_problems(decisions, qtype)
    problems += own_column_problems(data, decisions)

    results = {decisions.outcome, data.outcome} - {None}
    for field, read, what in (
        ("groups", decisions.exposed, "which rows are in which group"),
        ("variables", [v.column for v in decisions.variables], "what is held equal"),
    ):
        problems += [
            Problem(
                code="COLUMN_FORBIDDEN",
                field=field,
                message=f"{column} is the outcome: it cannot also say {what}.",
            )
            for column in sorted(results.intersection(read))
        ]

    if qtype in NEEDS_OUTCOME or qtype == "describe":
        if data.outcome is None and decisions.outcome is None:
            problems.append(
                Problem(
                    code="DATA_FACT_MISSING",
                    field="outcome",
                    message="This question needs an outcome and the data handoff names none. "
                    "Ask the data stage to declare it (a data request), or change the "
                    "question type.",
                )
            )
        elif decisions.outcome is None:
            problems.append(
                Problem(code="DECISION_INVALID", field="outcome", message="Choose the outcome.")
            )
        else:
            if data.outcome is not None and decisions.outcome != data.outcome:
                problems.append(
                    Problem(
                        code="COLUMN_UNKNOWN",
                        field="outcome",
                        message=f"This plan answers a question about {data.outcome}: set the "
                        f"outcome back, or hand on a question about {decisions.outcome}.",
                    )
                )
            if data.column(decisions.outcome) is None:
                problems.append(
                    Problem(
                        code="COLUMN_UNKNOWN",
                        field="outcome",
                        message=f"{decisions.outcome} is not a column of the data.",
                    )
                )

    if (
        qtype in ("predict", "compare_methods", "ablation", "compare_groups")
        and data.outcome_kind == "categorical"
    ):
        problems.append(
            Problem(
                code="DATA_FACT_MISSING",
                field="outcome",
                message=f"The table does not hold {data.outcome} as numbers, and no value of it "
                "is named as the event. Send the data stage a request: to store it as numbers "
                "where its values are amounts (saying it is a number changes no cell), or to name "
                "the event of two classes. More than two classes come in a later version.",
            )
        )
    elif qtype != "explore":
        problems += metric_problems(question, data, decisions, standard)

    if decisions.sesoi_unknown:
        problems.append(
            Problem(
                code="SMALLEST_DIFFERENCE_MISSING",
                field="sesoi",
                message="No smallest difference: the result will give an interval only, with no "
                "'meaningful' or 'equivalent' conclusion. Added as a limit and a question for "
                "your advisor.",
                blocking=False,
            )
        )

    if qtype == "compare_groups":
        if not decisions.exposed and own.estimator(decisions) is None:
            problems.append(
                Problem(
                    code="DECISION_INVALID",
                    field="groups",
                    message="State the two groups compared (groups), or the amount whose "
                    "relation with the outcome is asked (exposure).",
                )
            )
        for column in decisions.exposed:
            problems += _usable(data, column, "groups")
        for answer in decisions.variables:
            problems += _usable(data, answer.column, "variables")

    if decisions.feature_sets:
        problems += _feature_set_problems(data, decisions, qtype)
    elif qtype == "compare_methods" or (qtype == "predict" and decisions.arms):
        # one model named for a prediction is read against the baseline
        problems += _arm_problems(data, decisions, standard, 1 if qtype == "predict" else 2)
        resolved = [own.arm(decisions, standard, a) for a in decisions.arms]
        if qtype == "predict" and any(a and a.factor != "model" for a in resolved):
            problems.append(
                Problem(
                    code="DECISION_INVALID",
                    field="arms",
                    message="A prediction compares models: name the models as arms.",
                )
            )

    if qtype == "ablation":
        problems += _ablation_problems(data, decisions, standard)

    if qtype in ("predict", "compare_methods", "ablation", "forecast"):
        for column in decisions.features:
            problems += _usable(data, column, "features")

    if qtype == "cluster":
        if len(decisions.features) < 2:
            problems.append(
                Problem(
                    code="DECISION_INVALID",
                    field="features",
                    message="Choose at least two variables to cluster on.",
                )
            )
        for column in decisions.features:
            problems += _usable(data, column, "features")

    if qtype == "forecast":
        if decisions.horizon is None:
            problems.append(
                Problem(
                    code="DECISION_INVALID", field="horizon", message="Enter the forecast horizon."
                )
            )
        if not (data.constrained("time_index") or data.constrained("keep_row_order")):
            problems.append(
                Problem(
                    code="DATA_FACT_MISSING",
                    field="horizon",
                    message="A forecast needs the time order of the rows, and the data handoff "
                    "gives none. Ask the data stage to set the time column.",
                )
            )
    return problems


def _feature_set_problems(data: DataFacts, decisions: Decisions, qtype: str) -> list[Problem]:
    """Nested sets of columns, one model reading each: two sets at least, each holding the one
    before it and adding to it, every column usable, and no other factor varied beside them."""
    from logos_design.fill import FEATURE_SET_TYPES

    def problem(message: str) -> Problem:
        return Problem(code="DECISION_INVALID", field="feature_sets", message=message)

    if qtype not in FEATURE_SET_TYPES:
        return [
            problem("Sets of columns are compared only by a prediction or a method comparison.")
        ]
    sets = decisions.feature_sets
    found: list[Problem] = []
    if len(sets) < 2:
        found.append(problem("Name at least two sets of columns, the smaller one first."))
    if len({f.id for f in sets}) < len(sets):
        found.append(problem("Each set of columns needs its own id."))
    for before, after in zip(sets, sets[1:], strict=False):
        if not set(before.columns) < set(after.columns):
            found.append(
                problem(f"{after.label} must hold every column of {before.label} and add one.")
            )
    if decisions.arms:
        found.append(problem("Compare sets of columns or arms, not both: one factor at a time."))
    for column in dict.fromkeys(c for f in sets for c in f.columns):
        found += _usable(data, column, "feature_sets")
    return found


def removable(decisions: Decisions, standard: Standard) -> dict[str, dict]:
    """The parts of the pipeline an ablation can take out: the standard's, and each step written
    for the study."""
    return standard.ablation_components | {
        own.PREFIX + m.id: {"step": own.PREFIX + m.id, "label": m.label}
        for m in decisions.own_methods
        if m.kind == "step"
    }


def _ablation_problems(data: DataFacts, decisions: Decisions, standard: Standard) -> list[Problem]:
    """An ablation removes each named component of the full pipeline in turn."""
    components = removable(decisions, standard)
    names = [a.removeprefix("ablation:") for a in decisions.arms]
    unknown = [n for n in names if n not in components]
    if unknown:
        return [
            Problem(
                code="DECISION_INVALID",
                field="arms",
                message=f"Unknown components: {', '.join(unknown)}. Choose from: "
                + ", ".join(components)
                + ".",
            )
        ]
    if not names:
        return [
            Problem(
                code="DECISION_INVALID",
                field="arms",
                message="Choose at least one component of the pipeline to remove in turn.",
            )
        ]
    problems = []
    for name in names:
        needs = components[name].get("needs")
        if needs is not None and needs != data.outcome_kind:
            problems.append(
                Problem(
                    code="CHOICE_NOT_ALLOWED",
                    field="arms",
                    message=f"{components[name]['label']} needs a {needs} outcome; this one is "
                    f"{data.outcome_kind}.",
                )
            )
    return problems


def _arm_problems(
    data: DataFacts, decisions: Decisions, standard: Standard, least: int = 2
) -> list[Problem]:
    arms = [own.arm(decisions, standard, a) for a in decisions.arms]
    unknown = [a for a, found in zip(decisions.arms, arms, strict=True) if found is None]
    offered = (
        "Arms the platform offers: constant (the share of positives or the mean), "
        + ", ".join(a.id for a in standard.arms())
    )
    if unknown:
        return [
            Problem(
                code="DECISION_INVALID",
                field="arms",
                message=f"Unknown arms: {', '.join(unknown)}. {offered}.",
            )
        ]
    known = [a for a in arms if a is not None]
    if len(known) < least:
        return [
            Problem(
                code="DECISION_INVALID",
                field="arms",
                message=f"Choose at least two arms to compare. {offered}.",
            )
        ]
    factors = {a.factor for a in known}
    if len(factors) > 1:
        return [
            Problem(
                code="DECISION_INVALID",
                field="arms",
                message="Compare the levels of one factor at a time (for example, imbalance "
                "handling); comparing several factors together is a later version.",
            )
        ]
    problems = []
    for arm in known:
        if arm.needs is not None and arm.needs != data.outcome_kind:
            problems.append(
                Problem(
                    code="CHOICE_NOT_ALLOWED",
                    field="arms",
                    message=f"{arm.label} needs a {arm.needs} outcome; this one is "
                    f"{data.outcome_kind}.",
                )
            )
    return problems
