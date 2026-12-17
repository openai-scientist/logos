"""Fill a design by the standard: from the inputs and the researcher's decisions to a Protocol.

What the field agrees on is code here and cannot be changed by a deviation (level 1, EX-ED-19):
data in time order is split by time, a unit with several rows stays whole, every step that learns
runs inside the folds, a comparison or a prediction has a baseline, and the rule is fixed before
any result. Everything else comes from the standard (level 2) and may be changed with a reason
(a deviation, BR-ED-10). Nothing here calls a model: the same inputs give the same Protocol."""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations
from typing import Any

from logos_design import decide, own, parts, precision, reading, rules, science
from logos_design import diagnosis as diagnose
from logos_design.ceiling import ceiling as compute_ceiling
from logos_design.ceiling import check_pinnable
from logos_design.model import (
    Alternative,
    Analysis,
    Ceiling,
    Choice,
    Config,
    DataFacts,
    Decisions,
    Deviation,
    Diagnosis,
    ExecutionContract,
    FamilyCombine,
    Precision,
    Protocol,
    QuestionFacts,
    Rule,
    Validation,
)
from logos_design.problems import Problem
from logos_design.standard import Standard, load, standard_of

#: Fields a deviation may change (level 2), and how to read the standard's value of each.
DEVIABLE = (
    "validation.folds",
    "validation.repeats",
    "validation.origins",
    "validation.resamples",
    "validation.tuning",
    "validation.screening",
    "analysis.multiplicity",
    "analysis.test",
)
#: Level 1: never changed, whatever the reason (EX-ED-19).
FIXED = (
    "validation.scheme",
    "validation.learned_in_fold",
    "validation.group_by",
    "validation.time_by",
    "validation.sealed",
    "validation.blind",
    "analysis.rule",
    "matrix.baseline",
)
SCALED_MODELS = (
    "logistic_regression",
    "linear_regression",
    "svm",
    "knn",
    "kmeans",
    "gaussian_mixture",
)
DEFAULT_LEVEL = {
    "imbalance": "imbalance:none",
    "scaling": "scaling:none",
    "tuning": "tuning:defaults",
}
LAKENS_RESOURCES = "Resource constraints (the data are fixed), with a check of accuracy"
LAKENS_ACCURACY = "Accuracy (planning for precision)"


@dataclass(frozen=True)
class Aggregates:
    """Counts and spreads a precision check needs; never a relation to the outcome."""

    n_a: int | None = None
    n_b: int | None = None
    sd: float | None = None
    p_a: float | None = None
    p_b: float | None = None
    n: int | None = None
    design_effect: float = 1.0
    #: The share missing of each column the plan reads (the outcome on the exploration rows only).
    missing: dict[str, float] | None = None
    #: Each adjusted column by group: the standardized difference and a short summary per group.
    balance: dict[str, dict[str, Any]] | None = None
    #: The levels of each categorical column a model reads (its parameters).
    levels: dict[str, int] | None = None


@dataclass
class Filled:
    protocol: Protocol
    problems: list[Problem] = field(default_factory=list)


def _main_columns(question: QuestionFacts, data: DataFacts, d: Decisions) -> list[str]:
    columns = [d.outcome or data.outcome or ""]
    if d.groups is not None:
        columns += [f.column for f in d.groups.a + d.groups.b]
    return [c for c in columns if c]


#: The roles of the data stage a predictor may hold when the researcher names none.
PREDICTOR_ROLES = (None, "measure", "other", "stratum")
PREDICTIVE = ("predict", "compare_methods", "ablation", "forecast")


def predictors(question: QuestionFacts, data: DataFacts, d: Decisions) -> list[str]:
    """The variables the models read: those the researcher named, or for a prediction every
    usable column (not the outcome, not forbidden, not measured after it, no open timing
    question, not an identifier, a unit, a time or a weight)."""
    if question.question_type not in (*PREDICTIVE, "cluster"):
        return []
    if d.feature_sets:
        return list(dict.fromkeys(c for f in d.feature_sets for c in f.columns))
    if d.features:
        return list(dict.fromkeys(d.features))
    if question.question_type == "cluster":
        return []
    outcome = d.outcome or data.outcome
    return [
        c.name
        for c in data.columns
        if c.name != outcome
        and c.role in PREDICTOR_ROLES
        and not (c.forbidden or c.measured_after_outcome or c.timing_open)
    ]


def _used_columns(question: QuestionFacts, data: DataFacts, d: Decisions) -> list[str]:
    columns = (
        _main_columns(question, data, d)
        + [v.column for v in d.variables]
        + predictors(question, data, d)
    )
    return list(dict.fromkeys(c for c in columns if c))


def _steps(model: str, arm_step: str | None = None) -> list[str]:
    steps = ["impute_missing", "encode_categories"]
    if model in SCALED_MODELS:
        steps.append("scale_numeric")
    if arm_step:
        steps.append(arm_step)
    return steps


def _baseline_model(data: DataFacts, s: Standard) -> str:
    key = "baseline_binary" if data.outcome_kind == "binary" else "baseline_continuous"
    return s.models[key]


def _matrix(question: QuestionFacts, data: DataFacts, d: Decisions, s: Standard) -> list[Config]:
    qtype = question.question_type
    metric = d.primary_metric or ""
    if qtype == "describe":
        weighted = bool(data.constrained("weights"))
        return [
            Config(
                id="E1",
                model=f"estimate:{metric}{':weighted' if weighted else ''}",
                role="estimate",
            )
        ]
    if qtype == "compare_groups":
        return [Config(id="E1", model=f"registered:{metric}", role="estimate")]
    if qtype == "cluster":
        configs = []
        for algorithm in s.models["cluster"]:
            for k in s.models["cluster_k"]:
                configs.append(
                    Config(
                        id=f"K{len(configs) + 1}",
                        model=f"{algorithm}:k={k}",
                        steps=_steps(algorithm),
                        role="compared",
                    )
                )
        return configs
    if qtype == "explore":
        return [Config(id="S1", model="screen", role="estimate")]
    if qtype == "forecast":
        configs = [Config(id="C1", model=s.models["forecast_baseline"], role="baseline")]
        for model in s.models["forecast_menu"]:
            configs.append(
                Config(id=f"C{len(configs) + 1}", model=model, steps=_steps(model), role="compared")
            )
        return configs
    baseline = _baseline_model(data, s)
    if qtype == "ablation":
        return _ablation_matrix(d, s)
    if d.feature_sets and qtype in FEATURE_SET_TYPES:
        return _feature_set_matrix(d, baseline)
    if qtype == "predict" and d.arms:
        return _model_arms(d, s, baseline)
    if qtype == "predict":
        configs = [Config(id="C1", model=baseline, steps=_steps(baseline), role="baseline")]
        for model in [
            *s.models["menu"],
            *(f"own:{m.id}" for m in d.own_methods if m.kind == "model"),
        ]:
            configs.append(
                Config(
                    id=f"C{len(configs) + 1}",
                    model=model,
                    role="compared",
                    steps=[
                        *_steps(model),
                        *(f"own:{m.id}" for m in d.own_methods if m.kind == "step"),
                    ],
                )
            )
        return configs
    # compare_methods: the arms are levels of one factor
    arms = [a for a in (own.arm(d, s, x) for x in d.arms) if a is not None]
    if not arms:
        return [Config(id="C1", model=baseline, steps=_steps(baseline), role="baseline")]
    factor = arms[0].factor
    if factor == "model":
        configs = []
        models = [a.id.removeprefix("model:") for a in arms]
        if baseline not in models:
            configs.append(Config(id="C1", model=baseline, steps=_steps(baseline), role="baseline"))
        for arm in arms:
            model = arm.id.removeprefix("model:")
            configs.append(
                Config(
                    id=f"C{len(configs) + 1}",
                    model=model,
                    steps=_steps(model),
                    arm=arm.id,
                    role="baseline" if model == baseline else "compared",
                )
            )
        return configs
    if factor == "own_step":
        return [
            Config(
                id=f"C{i}",
                model=baseline,
                steps=_steps(
                    baseline, None if a.id == "own_step:none" else a.id.removeprefix("step:")
                ),
                arm=a.id,
                role="baseline" if a.id == "own_step:none" else "compared",
            )
            for i, a in enumerate(arms, 1)
        ]
    default = DEFAULT_LEVEL.get(factor)
    configs = []
    for model, default_role in ((baseline, "baseline"), (s.models["reference"], "reference")):
        levels = ([default] if default and default not in d.arms else []) + list(d.arms)
        for level in levels:
            arm_step = None if level == default else level.split(":", 1)[1]
            configs.append(
                Config(
                    id=f"C{len(configs) + 1}",
                    model=model,
                    steps=_steps(model, arm_step),
                    arm=level,
                    role=default_role if level == default else "compared",
                )
            )
    return configs


def _model_arms(d: Decisions, s: Standard, baseline: str) -> list[Config]:
    """A prediction that names the models it compares runs those models only: the constant
    first when named (each model is read against it), else the first one named."""
    arms = [a for a in (own.arm(d, s, x) for x in d.arms) if a is not None and a.factor == "model"]
    models = list(dict.fromkeys(a.id.removeprefix("model:") for a in arms)) or [baseline]
    if "constant" in models:
        models = ["constant", *(m for m in models if m != "constant")]
    return [
        Config(
            id=f"C{i}",
            model=m,
            steps=[] if m == "constant" else _steps(m),
            arm=f"model:{m}",
            role="baseline" if i == 1 else "compared",
        )
        for i, m in enumerate(models, 1)
    ]


#: The questions a comparison of nested sets of columns answers.
FEATURE_SET_TYPES = ("predict", "compare_methods")


def _feature_set_matrix(d: Decisions, model: str) -> list[Config]:
    """The constant baseline, then one model of the standard's baseline reading each set of
    columns, smallest first: each set is compared with the one before it, the smallest with the
    constant baseline."""
    model = next((f"own:{m.id}" for m in d.own_methods if m.kind == "model"), model)
    common = [f"own:{m.id}" for m in d.own_methods if m.kind == "step"]
    configs = [Config(id="C1", model="constant", role="baseline")]
    for f in d.feature_sets:
        configs.append(
            Config(
                id=f"C{len(configs) + 1}",
                model=model,
                steps=[*_steps(model), *common],
                arm=f"features:{f.id}",
                columns=list(f.columns),
                role="compared",
            )
        )
    return configs


def _ablation_matrix(d: Decisions, s: Standard) -> list[Config]:
    """The full pipeline (the point of reference) and, for each component named, the pipeline
    without it; every other step stays."""
    model = s.models["reference"]
    components = s.ablation_components
    names = [a.split(":", 1)[1] for a in d.arms if a.split(":", 1)[-1] in components]
    full = _steps(model) + [components[n]["step"] for n in names]
    if "scaling" in names and "scale_numeric" in full:
        full.remove("scale_numeric")
    configs = [Config(id="C1", model=model, steps=full, role="baseline")]
    for name in names:
        step = components[name]["step"]
        configs.append(
            Config(
                id=f"C{len(configs) + 1}",
                model=model,
                steps=[x for x in full if x != step],
                arm=f"ablation:{name}",
                role="compared",
            )
        )
    return configs


def _comparisons(question: QuestionFacts, d: Decisions, matrix: list[Config]) -> int:
    qtype = question.question_type
    if d.feature_sets and qtype in FEATURE_SET_TYPES:
        return len(d.feature_sets)
    if qtype == "compare_groups":
        return 1
    if qtype in ("predict", "forecast", "ablation"):
        return sum(1 for c in matrix if c.role == "compared")
    if qtype == "compare_methods":
        arms = list(dict.fromkeys(d.arms))
        if arms and arms[0].startswith("model:"):
            return len(list(combinations(arms, 2)))
        models = len({c.model for c in matrix})
        return models * len(list(combinations(arms, 2)))
    return 0


def _validation(
    question: QuestionFacts,
    data: DataFacts,
    d: Decisions,
    s: Standard,
    ceil: Ceiling,
    level: str,
) -> tuple[Validation, list[Choice]]:
    qtype = question.question_type
    defaults = s.defaults
    time_by = sorted(
        {
            c
            for r in data.constrained("time_index") + data.constrained("keep_row_order")
            for c in r.columns
        }
    )
    group_by = sorted({c for r in data.constrained("split_by_group") for c in r.columns})
    has_time = bool(data.constrained("time_index") or data.constrained("keep_row_order"))
    sealed = level == "confirmation" and ceil.basis == "sealed_part"
    blind = level == "confirmation" and ceil.basis == "blind_all_rows"
    locked: list[Alternative] = []
    learned = ["impute_missing", "encode_categories", "scale_numeric"]
    learned += [f"learn_in_fold:{c}" for r in data.constrained("learn_in_fold") for c in r.columns]
    for arm_id in d.arms:
        arm = own.arm(d, s, arm_id)
        if arm is not None and arm.learns:
            learned.append(arm_id)
    tuning = defaults["tuning"]
    if any(a.startswith("tuning:") for a in d.arms):
        tuning = "per_arm"
    if qtype == "ablation":
        tuning = "per_arm"  # tuning is a component like the others: on where the plan says
        for name in (a.split(":", 1)[-1] for a in d.arms):
            component = s.ablation_components.get(name)
            if component is not None and component.get("learns"):
                learned.append(f"ablation:{name}")

    if qtype in PREDICTIVE:
        if has_time and group_by:
            scheme = "rolling_origin_grouped"
        elif has_time:
            scheme = "rolling_origin"
        elif group_by:
            scheme = "group_kfold"
        else:
            scheme = "repeated_kfold"
        file_order = data.file_order_only()
        if has_time:
            key = "shuffled_kfold_time"
            if file_order and "shuffled_kfold_file_order" in s.data["schemes"]["locked"]:
                key = "shuffled_kfold_file_order"
            locked.append(Alternative(value="shuffled k-fold", why_not=s.locked_why(key)))
        if group_by:
            locked.append(
                Alternative(value="k-fold by rows", why_not=s.locked_why("row_kfold_groups"))
            )
        if data.rows < 1000 and not sealed:
            locked.append(
                Alternative(value="one held-out part", why_not=s.locked_why("single_holdout_small"))
            )
        v = Validation(
            scheme=scheme,
            folds=None if scheme.startswith("rolling") else defaults["folds"],
            repeats=defaults["repeats"] if scheme == "repeated_kfold" else None,
            origins=defaults["origins"] if scheme.startswith("rolling") else None,
            group_by=group_by,
            time_by=time_by,
            sealed=sealed,
            blind=blind,
            tuning=tuning,
            learned_in_fold=list(dict.fromkeys(learned)),
            locked_out=locked,
        )
        why = s.scheme_why(scheme, file_order) + (
            " " + s.scheme_why("sealed_part") if sealed else ""
        )
    elif qtype in ("compare_groups", "describe"):
        scheme = "sealed_part" if sealed else ("none_blind" if blind else "none")
        locked.append(
            Alternative(
                value="cross-validation", why_not=s.locked_why("prediction_schemes_inference")
            )
        )
        v = Validation(
            scheme=scheme,
            group_by=group_by,
            time_by=time_by,
            sealed=sealed,
            blind=blind,
            tuning="none",
            learned_in_fold=[],
            locked_out=locked,
        )
        why = s.scheme_why(scheme)
    elif qtype == "cluster":
        v = Validation(
            scheme="bootstrap_stability",
            resamples=defaults["cluster_resamples"],
            tuning="none",
            learned_in_fold=["scale_numeric"],
        )
        why = s.scheme_why("bootstrap_stability")
    else:
        v = Validation(scheme="exploration_part", tuning="none")
        why = s.scheme_why("exploration_part")
    choice = Choice(
        field="validation.scheme", value=v.scheme, set_by="standard", why=why, alternatives=locked
    )
    return v, [choice]


def _rule(question: QuestionFacts, d: Decisions, s: Standard) -> Rule:
    qtype = question.question_type
    higher = s.higher_is_better(d.primary_metric or "")
    if qtype == "describe" and d.target is not None:
        return rules.precision_rule(d.target)
    if qtype == "cluster" and d.target is not None:
        return rules.stability_rule(d.target)
    if qtype == "explore":
        return rules.screen_rule()
    compared, reference = sides(question, d, s)
    return rules.comparison(
        sesoi=d.sesoi, higher_is_better=higher, compared=compared, reference=reference
    )


def sides(question: QuestionFacts, d: Decisions, s: Standard) -> tuple[str, str]:
    """What a comparison compares, and with what: the words of its rule."""
    qtype = question.question_type
    if qtype == "compare_groups" and d.groups is not None:
        compared, reference = d.groups.a_label, d.groups.b_label
    elif d.feature_sets and qtype in FEATURE_SET_TYPES:
        compared = "Each set of columns (against the set before it)"
        reference = "the set before it (the smallest: the constant baseline)"
    elif qtype == "ablation":
        # the difference is each pipeline without a component minus the full pipeline: "worse"
        # says the component matters
        compared = "Each pipeline without one component (against the full pipeline)"
        reference = "the full pipeline"
    elif qtype == "compare_methods" and len(d.arms) >= 2:
        labels = [a.label if (a := own.arm(d, s, name)) else name for name in d.arms]
        compared, reference = labels[-1], labels[0]
    else:
        compared, reference = "the model", "the baseline"
    return compared, reference


def _test(question: QuestionFacts, v: Validation, s: Standard) -> str:
    qtype = question.question_type
    if qtype == "compare_groups":
        return s.test("registered")
    if qtype == "describe":
        return s.test("describe")
    if qtype == "cluster":
        return s.test("cluster")
    if qtype == "explore":
        return s.test("explore")
    if v.sealed:
        return s.test("sealed_part")
    return s.test(v.scheme)


def _precision(
    question: QuestionFacts, data: DataFacts, d: Decisions, agg: Aggregates | None
) -> Precision | None:
    qtype = question.question_type
    if qtype in PREDICTIVE:
        return precision.pending(LAKENS_RESOURCES)
    if agg is None:
        return None
    if qtype == "compare_groups" and agg.n_a and agg.n_b:
        if data.outcome_kind == "binary":
            hw = precision.risk_difference(agg.n_a, agg.n_b, agg.p_a or 0.5, agg.p_b or 0.5)
        elif agg.sd is not None:
            hw = precision.mean_difference(agg.sd, agg.n_a, agg.n_b)
        else:
            return None
        return precision.judged(hw, d.sesoi, LAKENS_RESOURCES)
    if qtype == "describe" and agg.n:
        if data.outcome_kind == "binary":
            hw = precision.proportion(agg.n, agg.p_a or 0.5, agg.design_effect)
        elif agg.sd is not None:
            hw = precision.mean(agg.sd, agg.n, agg.design_effect)
        else:
            return None
        return precision.judged(hw, d.target, LAKENS_ACCURACY)
    return None


def _get(protocol: dict[str, Any], path: str) -> Any:
    head, tail = path.split(".", 1)
    return protocol[head][tail]


def _deviate(
    raw: dict[str, Any],
    deviations: list[Deviation],
    problems: list[Problem],
    s: Standard | None = None,
) -> list[Choice]:
    choices = []
    s = s or load()
    for dev in deviations:
        if dev.field in FIXED or dev.field not in DEVIABLE:
            problems.append(
                Problem(
                    code="EX-ED-19",
                    field=dev.field,
                    message=f"{dev.field} is fixed by a rule the field agrees on and cannot be "
                    "changed."
                    if dev.field in FIXED
                    else f"{dev.field} cannot be changed by a deviation.",
                )
            )
            continue
        standard_value = _get(raw, dev.field)
        if dev.standard_value != standard_value:
            problems.append(
                Problem(
                    code="EX-ED-21",
                    field=dev.field,
                    message=f"The deviation was written against {dev.standard_value!r} but the "
                    f"standard now gives {standard_value!r}: reload and write it again.",
                )
            )
            continue
        refused = s.deviation_problem(dev.field, dev.value, scheme=str(raw["validation"]["scheme"]))
        confirming = raw["validation"]["sealed"] or raw["validation"]["blind"]
        screens = dev.field == "validation.screening" and dev.value != "none"
        if refused is None and screens and confirming:
            why = s.data.get("deviations", {}).get("why", {})
            refused = why.get("screening", "Screening chooses on the data: never at confirmation.")
        if refused is not None:
            problems.append(
                Problem(
                    code="EX-ED-19",
                    field=dev.field,
                    message=f"{dev.field} cannot be set to {dev.value!r}: {refused}",
                )
            )
            continue
        head, tail = dev.field.split(".", 1)
        raw[head][tail] = dev.value
        choices.append(
            Choice(
                field=dev.field,
                value=dev.value,
                set_by="deviation",
                why=dev.reason,
                alternatives=[
                    Alternative(
                        value=str(standard_value),
                        why_not="the standard's value, changed with a reason",
                    )
                ],
            )
        )
    return choices


def fill(
    question: QuestionFacts,
    data: DataFacts,
    decisions: Decisions,
    *,
    standard: Standard | None = None,
    aggregates: Aggregates | None = None,
    deviations: list[Deviation] | None = None,
    sealed_held_by_other: bool = False,
    statement: str | None = None,
    twin: dict[str, Any] | None = None,
    family_combine: FamilyCombine | None = None,
    family_reason: str | None = None,
    alpha: float | None = None,
) -> Filled:
    """The Protocol these inputs and decisions give, with every problem found. Raises
    ``DesignError`` for inputs that may not be pinned (EX-ED-01, EX-ED-02). ``twin``: the metric of
    every fold of one repeat run on a twin of the data (``{config id: [fold, ...]}``), read by the
    diagnosis of a comparison of models (step 6). ``family_combine``: how the hypotheses handed
    on with this one are read together, as the researcher set it for the family (the standard's
    default when None), with ``family_reason``. ``alpha``: the level of each primary test the study
    set (``design.alpha``); the standard's when None."""
    s = (standard or load()).at_level(alpha)
    check_pinnable(question, data)
    problems = decide.check(question, data, decisions, s)
    qtype = question.question_type

    ceil = compute_ceiling(
        question,
        data,
        _used_columns(question, data, decisions),
        outcome=decisions.outcome or data.outcome,
        exposures=[f.column for f in decisions.groups.a + decisions.groups.b]
        if decisions.groups is not None
        else [],
        sealed_held_by_other=sealed_held_by_other,
    )
    if decisions.own_methods:
        unconfirmed = [
            m.label for m in decisions.own_methods if m.id not in decisions.own_method_confirmations
        ]
        if unconfirmed:
            ceil = ceil.model_copy(
                update={
                    "level": "exploration",
                    "reasons": [
                        *ceil.reasons,
                        "Researcher confirmation required for: " + ", ".join(unconfirmed) + ".",
                    ],
                }
            )
    level = decisions.level
    limits: list[str] = []
    if qtype in ("explore", "cluster") and level == "confirmation":
        problems.append(
            Problem(
                code="BR-ED-02",
                field="level",
                message="An exploration or a clustering stays an exploration until it is "
                "repeated on other data.",
            )
        )
        level = "exploration"
    if data.rows < s.defaults["min_rows"]:
        problems.append(
            Problem(
                code="EX-ED-11",
                field="level",
                message=f"Only {data.rows} rows: below {s.defaults['min_rows']}, a design is an "
                "exploration only.",
                blocking=level == "confirmation",
            )
        )
        level = "exploration"
    if level == "confirmation" and ceil.level == "exploration":
        problems.append(Problem(code="EX-ED-06", field="level", message=" ".join(ceil.reasons)))
        level = "exploration"
    if level == "exploration":
        limits += [r for r in ceil.reasons if ceil.level == "exploration"]

    derived = decide.roles(decisions) if qtype == "compare_groups" else {}
    adjust_for = [c for c, r in derived.items() if r == "confounder"]
    unclear = [c for c, r in derived.items() if r == "unclear"]
    if unclear:
        limits.append(f"Unclear variables left out of the main analysis: {', '.join(unclear)}.")
    if decisions.sesoi_unknown:
        limits.append("No smallest difference that matters: the result gives an interval only.")
    held_back = [
        c.name
        for c in data.columns
        if c.timing_open
        and not (c.forbidden or c.measured_after_outcome)
        and c.name != (decisions.outcome or data.outcome)
    ]
    if held_back and qtype in PREDICTIVE:
        limits.append(
            f"{len(held_back)} columns are left out of every model because the data stage did "
            f"not settle when they are measured: {', '.join(held_back)}. Answer their timing in "
            "the data Workspace and publish a new revision to use them."
        )

    matrix = _matrix(question, data, decisions, s)
    validation, choices = _validation(question, data, decisions, s, ceil, level)
    comparisons = _comparisons(question, decisions, matrix)
    multiplicity = "none_needed" if comparisons <= 1 else s.multiplicity(level)
    if qtype == "explore":
        multiplicity = "benjamini_hochberg"
    test = _test(question, validation, s)
    sensitivity = s.sensitivity(qtype, level)
    if qtype == "compare_groups" and not unclear and "with_unclear_variables" in sensitivity:
        sensitivity.remove("with_unclear_variables")
    if qtype == "describe" and not data.constrained("weights") and "unweighted" in sensitivity:
        sensitivity.remove("unweighted")
    secondary: list[str] = []
    if qtype in ("predict", "compare_methods", "ablation") and data.outcome_kind in (
        "binary",
        "continuous",
    ):
        secondary = [
            m for m in s.metrics(data.outcome_kind)["secondary"] if m != decisions.primary_metric
        ]
    elif qtype == "cluster":
        secondary = list(s.metrics("cluster")["secondary"])
    analysis = Analysis(
        primary_metric=decisions.primary_metric,
        secondary_metrics=secondary,
        test=test,
        multiplicity=multiplicity,
        comparisons=comparisons,
        rule=_rule(question, decisions, s),
        sensitivity=sensitivity,
    )

    choices = [
        Choice(field="level", value=level, set_by="researcher", why=" ".join(ceil.reasons)),
        Choice(
            field="primary_metric",
            value=decisions.primary_metric,
            set_by="researcher",
            why=s.metric_why(decisions.primary_metric or ""),
        ),
        Choice(
            field="sesoi",
            value=decisions.sesoi,
            set_by="researcher",
            why="Entered by the researcher; the standard has no default."
            if decisions.sesoi is not None
            else "The researcher answered 'I don't know'.",
        ),
        *choices,
        Choice(field="analysis.test", value=test, set_by="standard", why=s.test_why(test)),
        Choice(
            field="analysis.multiplicity",
            value=multiplicity,
            set_by="standard",
            why=f"{comparisons} comparisons counted from the matrix."
            + (
                f" Each is concluded on its own by the rule, its test adjusted by {multiplicity} "
                "across them; no average of them is tested. The hypothesis is answered for each "
                "comparison: it holds where that comparison's adjusted test passes, and the "
                "report names which ones did."
                if comparisons > 1
                else ""
            ),
        ),
    ]
    if any(c.role == "baseline" for c in matrix):
        choices.append(
            Choice(
                field="matrix.baseline",
                value=next(c.model for c in matrix if c.role == "baseline"),
                set_by="standard",
                why=s.models["why"]["baseline"],
            )
        )

    raw: dict[str, Any] = {"validation": validation.model_dump(), "analysis": analysis.model_dump()}
    deviation_choices = _deviate(raw, deviations or [], problems, s)
    if deviation_choices:
        validation = Validation.model_validate(raw["validation"])
        analysis = Analysis.model_validate(raw["analysis"])
        choices += deviation_choices

    found = _precision(question, data, decisions, aggregates)
    if found is not None and found.enough is False:
        problems.append(
            Problem(
                code="EX-ED-09",
                field="precision",
                message=found.note
                + " Choose: move to exploration, compare fewer arms, or ask for more data.",
                blocking=level == "confirmation",
            )
        )

    features = predictors(question, data, decisions)
    if qtype in PREDICTIVE:
        choices.append(
            Choice(
                field="features",
                value=features,
                set_by="researcher" if decisions.features else "standard",
                why="Named by the researcher."
                if decisions.features
                else "Every usable column of the data handoff: not the outcome, not forbidden, "
                "not measured after the outcome, no open timing question.",
            )
        )
        if not features:
            problems.append(
                Problem(
                    code="BR-ED-03",
                    field="features",
                    message="No usable variable is left to predict from: name the variables, "
                    "or ask the data stage which columns are known before the outcome.",
                )
            )

    used = list(dict.fromkeys(_used_columns(question, data, decisions) + features + adjust_for))
    nine = "S1" in s.data.get("steps", {})
    family = (
        reading.family_plan(question, level, family_combine, family_reason, s) if nine else None
    )
    if (
        family is not None
        and family.primary > 1
        and analysis.multiplicity in ("none", "none_needed")
    ):
        # the hypothesis is read with the others of its family: the analysis says so, and the
        # family part says how (Holm, every one must hold, or separate questions), so changing
        # how they combine changes no line the dry run runs
        analysis = analysis.model_copy(update={"multiplicity": "family"})
    if family is not None and family.primary > 1 and analysis.rule is not None:
        # the rule says how its tests are read with the family; kept beside its text and out of
        # the dry run's hash, since how the family combines changes no line the dry run runs
        texts: dict[str, str] = s.data.get("family", {}).get("rule", {})
        others = family.primary - 1
        base = s.alpha
        key = family.combine
        if key == "holm" and family.alpha == base:
            key = "holm_exploration"  # no level is shared out (see reading.family_plan)
        said = texts.get(key, "").format(
            others=f"{others} primary hypothes{'is' if others == 1 else 'es'}",
            alpha=family.alpha,
            base=base,
        )
        if said:
            rule = analysis.rule.model_copy(update={"family": said})
            analysis = analysis.model_copy(update={"rule": rule})
    elif comparisons > 1 and analysis.rule.template.startswith("comparison"):
        # several comparisons of one design: the same, within it
        method = {"holm": "Holm's method", "benjamini_hochberg": "Benjamini and Hochberg's "
                  "method", "bonferroni": "Bonferroni's method"}.get(multiplicity)  # fmt: skip
        said = s.data.get("family", {}).get("rule", {}).get("comparisons", "")
        if method and said:
            said = said.format(n=comparisons, method=method,
                               base=s.alpha)  # fmt: skip
            rule = analysis.rule.model_copy(update={"family": said})
            analysis = analysis.model_copy(update={"rule": rule})
    found_diagnosis = _diagnosis(
        question,
        decisions,
        s,
        matrix,
        validation,
        analysis,
        found,
        twin,
        alpha=family.alpha if family is not None else None,
        counts=_counts(aggregates),
    )
    rivals_found, rival_forks = parts.rivals(question, data) if nine else ([], [])
    off = {f.id: f.reason for f in decisions.forks_off}
    rival_forks = [
        f.model_copy(update={"kept": False, "reason_off": off[f.id]}) if f.id in off else f
        for f in rival_forks
    ]
    dag_found = (
        parts.dag_check(question, decisions, decisions.outcome or data.outcome, adjust_for, data)
        if nine
        else None
    )
    if dag_found is not None and not dag_found.valid:
        problems.append(
            Problem(
                code="EX-ED-30",
                field="variables",
                message="The adjustment set does not hold against the hypothesis's causal "
                "diagram: " + dag_found.problems[0],
                blocking=level == "confirmation",
            )
        )
    if nine:
        problems += _nine_step_problems(qtype, level, decisions, found_diagnosis)
        if (
            family is not None
            and family.combine == "separate"
            and not (family_reason or "").strip()
        ):
            problems.append(
                Problem(
                    code="EX-ED-32",
                    field="family",
                    message="Reading the hypotheses of the family as separate questions, with no "
                    "correction across them, needs a reason: say why no claim is made from the "
                    "family as a whole.",
                    blocking=level == "confirmation",
                )
            )
        if found_diagnosis.adequate is False:
            problems.append(
                Problem(
                    code="EX-ED-29",
                    field="diagnosis",
                    message="Power at the smallest difference is "
                    f"{found_diagnosis.power_at_sesoi:.0%}, below "
                    f"{s.data['diagnosis']['power_target']:.0%}: a 'no difference' result "
                    "would mean little. Keep it and state the low power as a limit, move to "
                    "exploration, compare fewer arms, or ask for more data.",
                    blocking=False,
                )
            )
        choices.append(
            Choice(
                field="sesoi_basis",
                value=decisions.sesoi_basis,
                set_by="researcher",
                why=(decisions.sesoi_source or "")
                or ("Not stated." if decisions.sesoi is not None else "No smallest difference."),
            )
        )

    all_forks = (
        parts.forks(analysis.sensitivity, data, decisions, used, s) + rival_forks if nine else []
    )
    compared, reference = sides(question, decisions, s)
    sci: dict[str, Any] = {}
    if nine:
        sci, found_problems = _science(
            question, data, decisions, level, features, adjust_for, analysis, found_diagnosis,
            aggregates, s,
        )  # fmt: skip
        problems += found_problems
    protocol = Protocol(
        standard=s.id,
        alpha=alpha if alpha is not None and alpha != load(s.id).alpha else None,
        question_type=qtype,
        features=features,
        question=question,
        data=data,
        decisions=decisions,
        ceiling=ceil,
        level=level,  # type: ignore[arg-type]
        adjust_for=adjust_for,
        roles=derived,
        matrix=matrix,
        validation=validation,
        analysis=analysis,
        precision=found,
        deviations=deviations or [],
        choices=choices,
        limits=list(dict.fromkeys(limits)),
        statement=statement,
        execution=_execution(qtype, level, s),
        **(
            {
                "estimand": parts.estimand(
                    question, data, decisions, matrix, validation, level, s, adjust_for
                ),
                "variables": parts.variables(
                    question, data, decisions, features, adjust_for, derived, validation
                ),
                "strategy": parts.strategy(data, decisions, ceil, level, validation, used),
                "if_then": parts.if_then(question, data, s),
                "diagnosis": found_diagnosis,
                "forks": all_forks,
                "rivals": rivals_found,
                "dag_check": dag_found,
                "margins": parts.margins(
                    question, decisions, decisions.primary_metric, found_diagnosis
                ),
                "readings": reading.readings(
                    question,
                    analysis.rule,
                    level,
                    compared=compared,
                    reference=reference,
                    diagnosis=found_diagnosis,
                    forks=all_forks,
                    rivals=rivals_found,
                    family=family,
                    s=s,
                    science=sci,
                ),
                "figures": reading.figures(
                    question,
                    data.outcome_kind,
                    decisions.primary_metric,
                    analysis.rule,
                    all_forks,
                    s,
                    adjusted=bool(adjust_for),
                    subgroups=bool(decisions.subgroups),
                ),
                "family": family,
                **sci,
            }
            if nine
            else {}
        ),
    )
    return Filled(protocol=protocol, problems=problems)


def diagnosis_of(protocol: Protocol, twin: dict[str, Any] | None, standard: Standard | None = None):
    """Step 6 again for a filled Protocol, once the dry run brought the twin's folds; None for a
    Protocol without the nine steps."""
    if protocol.diagnosis is None:
        return None
    s = standard or standard_of(protocol)
    return _diagnosis(
        protocol.question,
        protocol.decisions,
        s,
        protocol.matrix,
        protocol.validation,
        protocol.analysis,
        protocol.precision,
        twin,
        alpha=protocol.family.alpha if protocol.family is not None else None,
        counts={
            k: v
            for k, v in (protocol.diagnosis.inputs or {}).items()
            if k in ("n_a", "n_b", "sd", "pooled_share", "design_effect")
        },
    )


def _counts(agg: Aggregates | None) -> dict[str, Any]:
    """The counts a comparison's half-width is computed from: never a relation to the outcome
    (the share of the outcome is pooled over both groups)."""
    if agg is None or not agg.n_a or not agg.n_b:
        return {}
    found: dict[str, Any] = {"n_a": agg.n_a, "n_b": agg.n_b}
    if agg.sd is not None:
        found["sd"] = agg.sd
    elif agg.p_a is not None:
        found["pooled_share"] = agg.p_a
    if agg.design_effect != 1.0:
        found["design_effect"] = agg.design_effect
    return found


def readings_of(protocol: Protocol, standard: Standard | None = None):
    """The readings again for a filled Protocol whose diagnosis changed (the twin's folds came)."""
    if not protocol.readings:
        return protocol.readings
    s = standard or standard_of(protocol)
    compared, reference = sides(protocol.question, protocol.decisions, s)
    return reading.readings(
        protocol.question,
        protocol.analysis.rule,
        protocol.level,
        compared=compared,
        reference=reference,
        diagnosis=protocol.diagnosis,
        forks=protocol.forks,
        rivals=protocol.rivals,
        family=protocol.family,
        s=s,
    )


def _diagnosis(
    question: QuestionFacts,
    d: Decisions,
    s: Standard,
    matrix: list[Config],
    v: Validation,
    analysis: Analysis,
    found: Precision | None,
    twin: dict[str, Any] | None,
    *,
    alpha: float | None = None,
    counts: dict[str, Any] | None = None,
) -> Diagnosis:
    """Step 6, from the counts (a comparison of groups, a description) or from the twin's folds
    (a comparison of models). ``alpha``: the level the family of hypotheses gives this test (the
    standard's when None). ``counts``: the group sizes and the spread the half-width came from,
    shown with it so a reader can redo it."""
    qtype = question.question_type
    rules_of = s.data.get("diagnosis", {"alpha": 0.05, "power_target": 0.8, "margins": [1.0]})
    common = {
        "alpha": float(alpha if alpha is not None else rules_of["alpha"]),
        "target": float(rules_of["power_target"]),
        "margins": [float(m) for m in rules_of["margins"]],
        "comparisons": analysis.comparisons,
        "multiplicity": analysis.multiplicity,
    }
    if qtype in ("cluster", "explore"):
        return diagnose.not_applicable()
    if qtype == "describe":
        if found is None or found.half_width is None:
            return diagnose.pending(common["alpha"])
        return Diagnosis(
            method="analytic",
            se=round(found.half_width / float(s.defaults["z"]), 6),
            adequate=found.enough,
            inputs={"half_width": found.half_width, "target": d.target},
            note=found.note,
        )
    if qtype == "compare_groups":
        if found is None or found.half_width is None:
            return diagnose.pending(common["alpha"])
        return diagnose.analytic(
            found.half_width,
            z=float(s.defaults["z"]),
            sesoi=d.sesoi,
            inputs={"half_width": found.half_width, **(counts or {})},
            **common,
        )
    baseline = next((c.id for c in matrix if c.role == "baseline"), None)
    compared = [c.id for c in matrix if c.role == "compared"]
    if not twin or baseline is None or not compared or not d.primary_metric:
        return diagnose.pending(common["alpha"])
    differences = diagnose.fold_differences(twin, baseline, compared, d.primary_metric)
    made = diagnose.from_twin(
        differences,
        folds=int(v.folds or v.origins or 0),
        repeats=int(v.repeats or 1),
        sesoi=d.sesoi,
        inflation=float(rules_of.get("twin_inflation", 1.0)),
        **common,
    )
    return made or diagnose.pending(common["alpha"])


def _science(
    question: QuestionFacts,
    data: DataFacts,
    d: Decisions,
    level: str,
    features: list[str],
    adjust_for: list[str],
    analysis: Analysis,
    diagnosis: Diagnosis,
    agg: Aggregates | None,
    s: Standard,
) -> tuple[dict[str, Any], list[Problem]]:
    """The parts of a statistical analysis plan beyond the core (``science``), and what they
    stop."""
    confirming = level == "confirmation"
    qtype = question.question_type
    outcome = d.outcome or data.outcome
    uses: dict[str, str] = {}
    if outcome:
        uses[outcome] = "outcome"
    if d.groups is not None:
        for f in d.groups.a + d.groups.b:
            uses.setdefault(f.column, "group")
    for c in adjust_for:
        uses.setdefault(c, "adjust")
    for c in features:
        uses.setdefault(c, "feature")
    problems: list[Problem] = []
    missing = science.missing_plan(question, data, d, uses, agg.missing if agg else None, s)
    if science.needs_mechanism(missing, s):
        problems.append(
            Problem(
                code="EX-ED-33",
                field="missing_mechanism",
                message=f"{missing.largest:.0%} of a column the plan reads is missing: say why "
                "values are missing (completely at random, at random given other columns, or "
                "because of the missing value itself), so the plan can say what its result "
                "rests on.",
                blocking=confirming,
            )
        )
    found_balance = science.balance(question, adjust_for, agg.balance if agg else None, s)
    if found_balance is not None and found_balance.verdict == "severe":
        problems.append(
            Problem(
                code="EX-ED-34",
                field="balance",
                message=found_balance.text,
                blocking=False,
            )
        )
    sd = agg.sd if agg else None
    baseline = agg.p_a if agg else None
    e_plan = science.e_value_plan(
        question, data.outcome_kind, d.sesoi, diagnosis.detectable, baseline, sd, s
    )
    size = science.sample_size(
        question,
        data.outcome_kind,
        agg.n if agg else None,
        science.parameters_of(features, agg.levels if agg else None),
        baseline,
        s,
    )
    if size is not None and not size.enough:
        problems.append(
            Problem(
                code="EX-ED-35",
                field="sample_size",
                message=size.text,
                blocking=confirming and qtype == "predict",
            )
        )
    known = {c.name: c for c in data.columns}
    for g in d.subgroups:
        col = known.get(g.column)
        bad = None
        if col is None:
            bad = "is not a column of the data"
        elif g.column == outcome:
            bad = "is the outcome"
        elif col.forbidden or col.measured_after_outcome:
            bad = "is measured after time zero or may not be used"
        elif col.timing_open:
            bad = "has an open question on when it is measured"
        if bad:
            problems.append(
                Problem(
                    code="EX-ED-36",
                    field="subgroups",
                    message=f"The subgroup {g.column} {bad}: a subgroup must be known before time "
                    "zero.",
                )
            )
    if (
        qtype == "compare_groups"
        and d.groups is not None
        and parts.group_exposure(d.groups) is None
    ):
        problems.append(
            Problem(
                code="EX-ED-37",
                field="groups",
                message="Execution reads two groups as one 0/1 group when they are two parts of "
                "one column that do not overlap: two numeric ranges (the rows between them left "
                "out) or two sets of its levels. These groups use two columns or overlap, so "
                "Execution cannot run them: define both groups on one column.",
                blocking=confirming,
            )
        )
    subgroups = science.subgroup_plan(question, d, s)
    found = {
        "missing": missing,
        "balance": found_balance,
        "e_value": e_plan,
        "sample_size": size,
        "subgroups": subgroups,
        "tables": science.tables(
            question, data, d, features, adjust_for, analysis.sensitivity, subgroups, s
        ),
        "estimator": science.estimator(question, data, d, adjust_for, analysis.test, s),
    }
    return found, problems


def _nine_step_problems(qtype: str, level: str, d: Decisions, found: Diagnosis) -> list[Problem]:
    """What the nine steps ask of a confirmation: what the researcher knew of the data (step 3)
    and where the smallest difference comes from (step 5). At exploration they are warnings."""
    confirming = level == "confirmation"
    out: list[Problem] = []
    if not (d.known_before and d.known_before.strip()):
        out.append(
            Problem(
                code="EX-ED-26",
                field="known_before",
                message="Say what you knew of these data before this plan (papers, reports, "
                "tables you saw), or that you knew nothing else: a confirmation on existing data "
                "needs it (Van den Akker et al. 2021).",
                blocking=confirming,
            )
        )
    if d.sesoi is not None and d.sesoi_basis is None:
        out.append(
            Problem(
                code="EX-ED-27",
                field="sesoi_basis",
                message="Say where the smallest difference comes from: a published effect, what "
                "a user would act on, what the data can detect, or a named convention (Lakens, "
                "Scheel & Isager 2018).",
                blocking=confirming,
            )
        )
    if confirming and qtype in PREDICTIVE and found.method == "pending":
        out.append(
            Problem(
                code="EX-ED-28",
                field="diagnosis",
                message="Run the diagnosis before submitting a confirmation: it tells whether "
                "the design can detect the smallest difference that matters.",
                blocking=False,
            )
        )
    return out


def _execution(qtype: str, level: str, s: Standard) -> ExecutionContract:
    """What Execution must hold to: predictions scored by the platform, the code checked against
    the Protocol, the environment fingerprinted, the budgets of the standard, and at confirmation
    a re-check with seeds never used (BR-ED-16 to BR-ED-20)."""
    if qtype in ("compare_groups", "describe", "explore"):
        returns = "platform_method"
    elif qtype == "cluster":
        returns = "cluster_labels"
    else:
        returns = "predictions"
    return ExecutionContract(
        run_returns=returns,  # type: ignore[arg-type]
        unseen_seeds_recheck=level == "confirmation" and qtype in PREDICTIVE,
        budgets=s.budgets,
    )
