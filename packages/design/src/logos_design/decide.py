"""Check the researcher's decisions (step B1) and derive the role of each variable.

Every check returns ``Problem`` items named by the ED specification instead of raising, so the
screen can show them all at once. Code never fills a decision: a missing one is a problem."""

from __future__ import annotations

from logos_design import own
from logos_design.model import DataFacts, Decisions, QuestionFacts, Role, VariableAnswer
from logos_design.problems import Problem
from logos_design.standard import Standard

#: The question types whose main relation runs to an outcome.
NEEDS_OUTCOME = ("compare_groups", "predict", "compare_methods", "ablation", "forecast")


def role_of(answer: VariableAnswer) -> Role:
    """The role from the plain answers: a variable working can change is on the path (mediator),
    or a collider when the outcome changes it too; one that came before and working cannot change
    is a confounder; anything else is unclear."""
    if answer.changed_by_exposure == "yes":
        return "collider" if answer.changed_by_outcome == "yes" else "mediator"
    if answer.before == "yes" and answer.changed_by_exposure == "no":
        if answer.changed_by_outcome == "yes":
            return "unclear"
        return "confounder"
    return "unclear"


def roles(decisions: Decisions) -> dict[str, Role]:
    return {a.column: role_of(a) for a in decisions.variables}


def _usable(data: DataFacts, column: str, field: str) -> list[Problem]:
    found = data.column(column)
    if found is None:
        return [
            Problem(code="BR-ED-05", field=field, message=f"{column} is not a column of the data.")
        ]
    if found.forbidden:
        return [
            Problem(
                code="EX-ED-04",
                field=field,
                message=f"{column} is a forbidden column in the data handoff (known only after "
                "the outcome, or excluded by the data stage).",
            )
        ]
    if found.measured_after_outcome:
        return [
            Problem(
                code="EX-ED-04",
                field=field,
                message=f"{column} is measured after the outcome: using it would leak the answer.",
            )
        ]
    if found.timing_open:
        return [
            Problem(
                code="EX-ED-04",
                field=field,
                message=f"Whether {column} is known before the outcome is still an open question "
                "in the data stage. Ask the data stage (request 'xin dữ liệu') or use another "
                "column.",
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
            Problem(code="BR-ED-03", field="primary_metric", message="Choose one primary metric.")
        ]
    offered, locked = offered_metrics(qtype, data, standard)
    if metric in locked:
        return [Problem(code="EX-ED-05", field="primary_metric", message=locked[metric])]
    if metric not in offered:
        return [
            Problem(
                code="EX-ED-05",
                field="primary_metric",
                message=f"{metric} is not offered for this question; choose one of "
                f"{', '.join(offered)}.",
            )
        ]
    return []


def offered_metrics(
    qtype: str, data: DataFacts, standard: Standard
) -> tuple[list[str], dict[str, str]]:
    """The primary metrics offered for this question and data, and those locked with why."""
    kind = data.outcome_kind
    if qtype == "compare_groups":
        table = standard.metrics("compare_groups")
        return list(table.get(kind, [])), dict(table.get("locked", {}))
    if qtype == "describe":
        return list(standard.metrics("describe").get(kind, [])), {}
    if qtype == "cluster":
        return list(standard.metrics("cluster")["offered"]), {}
    if qtype == "forecast":
        return list(standard.metrics("forecast")["offered"]), {}
    if qtype in ("predict", "compare_methods", "ablation") and kind in ("binary", "continuous"):
        table = standard.metrics(kind)
        return list(table["offered"]), dict(table.get("locked", {}))
    return [], {}


def check(
    question: QuestionFacts, data: DataFacts, decisions: Decisions, standard: Standard
) -> list[Problem]:
    """Every problem of the decisions as they stand."""
    qtype = question.question_type
    problems: list[Problem] = own.plan_problems(decisions, qtype)

    if qtype in NEEDS_OUTCOME or qtype == "describe":
        if data.outcome is None and decisions.outcome is None:
            problems.append(
                Problem(
                    code="EX-ED-03",
                    field="outcome",
                    message="This question needs an outcome and the data handoff names none. "
                    "Ask the data stage to declare it (request 'xin dữ liệu'), or change the "
                    "question type.",
                )
            )
        elif decisions.outcome is None:
            problems.append(
                Problem(code="BR-ED-03", field="outcome", message="Choose the outcome.")
            )
        else:
            if data.outcome is not None and decisions.outcome != data.outcome:
                problems.append(
                    Problem(
                        code="BR-ED-05",
                        field="outcome",
                        message=f"The data stage declared {data.outcome} as the outcome; a "
                        "different outcome needs the data stage to declare it first.",
                    )
                )
            if data.column(decisions.outcome) is None:
                problems.append(
                    Problem(
                        code="BR-ED-05",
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
                code="EX-ED-03",
                field="outcome",
                message="The data stage has not declared which value of the outcome is the "
                "positive class (or the outcome has more than two values). Ask the data stage to "
                "declare it (request 'xin dữ liệu'); outcomes with more than two classes come in "
                "a later version.",
            )
        )
    elif qtype != "explore":
        problems += metric_problems(question, data, decisions, standard)

    needs_sesoi = qtype in ("compare_groups", "predict", "compare_methods", "ablation", "forecast")
    if needs_sesoi and decisions.sesoi is None and not decisions.sesoi_unknown:
        problems.append(
            Problem(
                code="BR-ED-04",
                field="sesoi",
                message="Enter the smallest difference that matters, in the unit of the "
                "outcome or metric, or answer 'I don't know'.",
            )
        )
    if decisions.sesoi_unknown:
        problems.append(
            Problem(
                code="EX-ED-08",
                field="sesoi",
                message="No smallest difference: the result will give an interval only, with no "
                "'meaningful' or 'equivalent' conclusion. Added as a limit and a question for "
                "your advisor.",
                blocking=False,
            )
        )

    if qtype in ("describe", "cluster") and decisions.target is None:
        what = (
            "the precision you need"
            if qtype == "describe"
            else "the stability a cluster must reach"
        )
        problems.append(Problem(code="BR-ED-04", field="target", message=f"Enter {what}."))

    if qtype == "compare_groups":
        if decisions.groups is None:
            problems.append(
                Problem(code="BR-ED-03", field="groups", message="State the two groups compared.")
            )
        else:
            for side in (decisions.groups.a, decisions.groups.b):
                for f in side:
                    problems += _usable(data, f.column, "groups")
        for answer in decisions.variables:
            problems += _usable(data, answer.column, "variables")

    if decisions.feature_sets:
        problems += _feature_set_problems(data, decisions, qtype)
    elif qtype == "compare_methods" or (qtype == "predict" and decisions.arms):
        problems += _arm_problems(data, decisions, standard)
        resolved = [own.arm(decisions, standard, a) for a in decisions.arms]
        if qtype == "predict" and any(a and a.factor != "model" for a in resolved):
            problems.append(
                Problem(
                    code="BR-ED-03",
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
                    code="BR-ED-03",
                    field="features",
                    message="Choose at least two variables to cluster on.",
                )
            )
        for column in decisions.features:
            problems += _usable(data, column, "features")

    if qtype == "forecast":
        if decisions.horizon is None:
            problems.append(
                Problem(code="BR-ED-03", field="horizon", message="Enter the forecast horizon.")
            )
        if not (data.constrained("time_index") or data.constrained("keep_row_order")):
            problems.append(
                Problem(
                    code="EX-ED-03",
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
        return Problem(code="BR-ED-03", field="feature_sets", message=message)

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


def _ablation_problems(data: DataFacts, decisions: Decisions, standard: Standard) -> list[Problem]:
    """An ablation removes each named component of the full pipeline in turn (standard v1.1)."""
    components = standard.ablation_components
    if not components:
        return [
            Problem(
                code="EX-ED-02",
                field="arms",
                message=f"The standard {standard.id} has no ablation: it comes with v1.1.",
            )
        ]
    names = [a.split(":", 1)[1] if a.startswith("ablation:") else a for a in decisions.arms]
    unknown = [n for n in names if n not in components]
    if unknown:
        return [
            Problem(
                code="BR-ED-03",
                field="arms",
                message=f"Unknown components: {', '.join(unknown)}. Choose from: "
                + ", ".join(components)
                + ".",
            )
        ]
    if not names:
        return [
            Problem(
                code="BR-ED-03",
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
                    code="EX-ED-05",
                    field="arms",
                    message=f"{components[name]['label']} needs a {needs} outcome; this one is "
                    f"{data.outcome_kind}.",
                )
            )
    return problems


def _arm_problems(data: DataFacts, decisions: Decisions, standard: Standard) -> list[Problem]:
    arms = [own.arm(decisions, standard, a) for a in decisions.arms]
    unknown = [a for a, found in zip(decisions.arms, arms, strict=True) if found is None]
    offered = "Arms of the standard: constant (the share of positives or the mean), " + ", ".join(
        a.id for a in standard.arms()
    )
    if unknown:
        return [
            Problem(
                code="BR-ED-03",
                field="arms",
                message=f"Unknown arms: {', '.join(unknown)}. {offered}.",
            )
        ]
    known = [a for a in arms if a is not None]
    if len(known) < 2:
        return [
            Problem(
                code="BR-ED-03",
                field="arms",
                message=f"Choose at least two arms to compare. {offered}.",
            )
        ]
    factors = {a.factor for a in known}
    if len(factors) > 1:
        return [
            Problem(
                code="BR-ED-03",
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
                    code="EX-ED-05",
                    field="arms",
                    message=f"{arm.label} needs a {arm.needs} outcome; this one is "
                    f"{data.outcome_kind}.",
                )
            )
    return problems
