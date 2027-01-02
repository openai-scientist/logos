"""Fill a design by the standard: from the inputs and the researcher's decisions to a Protocol.

What the field agrees on is code here and cannot be changed by a deviation (level 1):
data in time order is split by time, a unit with several rows stays whole, every step that learns
runs inside the folds, a comparison or a prediction has a baseline, and the rule is fixed before
any result. Everything else comes from the standard (level 2) and may be changed with a reason
(a deviation). Nothing here calls a model: the same inputs give the same Protocol."""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations
from typing import Any, Literal

from logos_design import check, decide, own, parts, precision, reading, rules, science, survey
from logos_design import comparisons as tests
from logos_design import diagnosis as diagnose
from logos_design.ceiling import ceiling as compute_ceiling
from logos_design.ceiling import check_pinnable
from logos_design.effect import Effect, effect_of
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
    DryRun,
    ExecutionContract,
    FamilyCombine,
    FamilyPlan,
    Level,
    Precision,
    Protocol,
    QuestionFacts,
    Rule,
    Validation,
)
from logos_design.parts import PREDICTIVE
from logos_design.problems import Problem
from logos_design.standard import CONSTANT, Standard, load

#: Fields a deviation may change (level 2), and how to read the standard's value of each.
DEVIABLE = (
    "validation.folds",
    "validation.repeats",
    "validation.origins",
    "validation.resamples",
    "validation.tuning",
    "validation.screening",
    "analysis.multiplicity",
)
#: Level 1: never changed, whatever the reason.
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
#: What the steps this module puts in ``validation.learned_in_fold`` do, as a paper names them.
LEARNED_STEPS = {
    "impute_missing": "imputation of missing values",
    "encode_categories": "encoding of categories",
    "scale_numeric": "scaling of numeric columns",
}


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
    #: How alike the outcome is within a unit whose rows repeat (the intraclass correlation, on
    #: the exploration rows without their groups), and the units of the rows answered on.
    icc: float | None = None
    units: int | None = None
    #: The share missing of each column the plan reads (the outcome on the exploration rows only).
    missing: dict[str, float] | None = None
    #: The share of the rows of the two groups with a value in every adjusted column.
    complete: float | None = None
    #: Each usable column by group: the standardized difference and a short summary per group.
    balance: dict[str, dict[str, Any]] | None = None
    #: The levels of each categorical column a model reads (its parameters).
    levels: dict[str, int] | None = None
    #: The values of each declared subgroup on the rows answered on.
    subgroup_levels: dict[str, int] | None = None
    #: The rows the share of a binary outcome, or the shape of a continuous one, was counted on
    #: (older records: not kept).
    share_rows: int | None = None
    #: The quantiles of a continuous outcome on the exploration rows, pooled over both groups:
    #: its shape (a skew) without any relation, for the power of a comparison of groups. On few
    #: rows they are nearly every outcome value (never tied to a row); the plan keeps only their
    #: hash and a summary.
    outcome_quantiles: list[float] | None = None
    #: The first and third quarter of the exposure when it is an amount, on the exploration rows.
    exposure_quarters: list[float] | None = None
    #: How many of the open rows with an outcome each ``restrict`` check leaves out, and of how
    #: many, by its filter: one that leaves out none, or all, tries nothing.
    left_out: dict[str, list[int]] | None = None
    #: The same among the rows each doubt of the data stage is about, by the id of the doubt.
    in_doubt: dict[str, dict[str, list[int]]] | None = None

    def planned(self, share: float | None, data: DataFacts) -> float:
        """The share a comparison of groups is planned with (``precision.planning_share``), over
        the rows it was counted on: when an older record did not keep them, the exploration rows
        the data stage holds (the share is read there, never on the sealed rows)."""
        if share is None:
            return 0.5
        explored = data.rows - (data.sealed.rows if data.sealed is not None else 0)
        rows = self.share_rows or explored or (self.n_a or 0) + (self.n_b or 0)
        return precision.planning_share(share, rows)


def _stepped(d: Decisions, agg: Aggregates | None) -> Decisions:
    """The decisions with the step of the exposure settled: the one stated, else from the first
    to the third quarter of its values, else 1. It is fixed here, before any result."""
    if d.exposure is None or d.exposure.step is not None:
        return d
    low, high = (agg.exposure_quarters if agg else None) or (0.0, 0.0)
    far = float(f"{high - low:.3g}")
    step, by = (far, "quarters") if far > 0 else (1.0, "one")
    # the words of a step nobody gave the size of would name another amount
    settled = {"step": step, "step_from": by, "words": None}
    return d.model_copy(update={"exposure": d.exposure.model_copy(update=settled)})


@dataclass
class Filled:
    protocol: Protocol
    problems: list[Problem] = field(default_factory=list)


def _main_columns(data: DataFacts, d: Decisions) -> list[str]:
    columns = [d.outcome or data.outcome or "", *d.exposed]
    return [c for c in columns if c]


#: The roles of the data stage a predictor may hold when the researcher names none.
PREDICTOR_ROLES = (None, "measure", "other", "stratum")


def predictors(
    question: QuestionFacts, data: DataFacts, d: Decisions
) -> tuple[list[str], list[str]]:
    """The variables the models read: those the researcher named, or for a prediction every
    usable column (not the outcome, not forbidden, not measured after it, no open timing
    question, not an identifier, a unit, a time or a weight). Where the timing of every usable
    column is open they are all read, and the plan says on what assumption. With them, the columns
    left out only because their timing is open."""
    if question.question_type not in (*PREDICTIVE, "cluster"):
        return [], []
    if d.feature_sets:
        return list(dict.fromkeys(c for f in d.feature_sets for c in f.columns)), []
    if d.features:
        return list(dict.fromkeys(d.features)), []
    if question.question_type == "cluster":
        return [], []
    outcome = d.outcome or data.outcome
    usable = [
        c
        for c in data.columns
        if c.name != outcome
        and c.role in PREDICTOR_ROLES
        and not (c.forbidden or c.measured_after_outcome)
    ]
    read = [c.name for c in usable if not c.timing_open] or [c.name for c in usable]
    return read, [c.name for c in usable if c.name not in read]


def _used_columns(question: QuestionFacts, data: DataFacts, d: Decisions) -> list[str]:
    columns = (
        _main_columns(data, d) + [v.column for v in d.variables] + predictors(question, data, d)[0]
    )
    return list(dict.fromkeys(c for c in columns if c))


def _categorical(question: QuestionFacts, data: DataFacts, d: Decisions) -> bool:
    """Whether a column the models read may hold categories: one the data stage calls
    categorical, or one whose kind it did not record. Only then is there anything to encode."""
    outcome = d.outcome or data.outcome
    kinds = [
        (data.column(c).kind if data.column(c) else None)
        for c in _used_columns(question, data, d)
        if c != outcome
    ]
    return not kinds or any(k != "continuous" for k in kinds)


def _steps(model: str, arm_step: str | None = None, *, categories: bool = True) -> list[str]:
    if model in CONSTANT:
        return []
    steps = ["impute_missing"] + (["encode_categories"] if categories else [])
    if model in SCALED_MODELS:
        steps.append("scale_numeric")
    if arm_step:
        steps.append(arm_step)
    return steps


def _baseline_model(data: DataFacts, s: Standard) -> str:
    key = "baseline_binary" if data.outcome_kind == "binary" else "baseline_continuous"
    return s.models[key]


def _matrix(question: QuestionFacts, data: DataFacts, d: Decisions, s: Standard) -> list[Config]:
    cats = _categorical(question, data, d)

    def steps(model: str, arm_step: str | None = None) -> list[str]:
        return _steps(model, arm_step, categories=cats)

    qtype = question.question_type
    metric = d.primary_metric or ""
    own_models = [own.PREFIX + m.id for m in d.own_methods if m.kind == "model"]
    own_steps = [own.PREFIX + m.id for m in d.own_methods if m.kind == "step"]
    if qtype == "describe":
        weighted = bool(data.constrained("weights")) and survey.followed(qtype, d)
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
                        steps=steps(algorithm),
                        role="compared",
                    )
                )
        return configs + [
            Config(id=f"K{i}", model=m, steps=[*steps(m), *own_steps], role="compared")
            for i, m in enumerate(own_models, len(configs) + 1)
        ]
    if qtype == "explore":
        return [Config(id="S1", model="screen", role="estimate")]
    if qtype == "forecast":
        configs = [Config(id="C1", model=s.models["forecast_baseline"], role="baseline")]
        for model in [*s.models["forecast_menu"], *own_models]:
            configs.append(
                Config(
                    id=f"C{len(configs) + 1}",
                    model=model,
                    steps=[*steps(model), *own_steps],
                    role="compared",
                )
            )
        return configs
    baseline = _baseline_model(data, s)
    if qtype == "ablation":
        return _ablation_matrix(d, s, categories=cats)
    if d.feature_sets and qtype in FEATURE_SET_TYPES:
        return _feature_set_matrix(d, baseline, categories=cats)
    if qtype == "predict" and d.arms:
        if len(d.arms) == 1:  # one model is read against the baseline, which itself is read
            # against the constant
            only = own.arm(d, s, d.arms[0])
            against = "constant" if only and only.id == f"model:{baseline}" else baseline
            d = d.model_copy(update={"arms": [f"model:{against}", *d.arms]})
        return _model_arms(d, s, baseline, categories=cats)
    if qtype == "predict":
        configs = [Config(id="C1", model=baseline, steps=steps(baseline), role="baseline")]
        for model in [*s.models["menu"], *own_models]:
            configs.append(
                Config(
                    id=f"C{len(configs) + 1}",
                    model=model,
                    role="compared",
                    steps=[*steps(model), *own_steps],
                )
            )
        return configs
    # compare_methods: the arms are levels of one factor
    arms = [a for a in (own.arm(d, s, x) for x in d.arms) if a is not None]
    if not arms:
        return [Config(id="C1", model=baseline, steps=steps(baseline), role="baseline")]
    factor = arms[0].factor
    if factor == "model":
        configs = []
        models = [a.id.removeprefix("model:") for a in arms]
        # the constant baseline, when it is an arm, is what the others are read against
        baseline = next((m for m in models if m in CONSTANT), baseline)
        if baseline not in models:
            configs.append(
                Config(
                    id="C1",
                    model=baseline,
                    steps=steps(baseline),
                    role="baseline",
                )
            )
        for arm in arms:
            model = arm.id.removeprefix("model:")
            configs.append(
                Config(
                    id=f"C{len(configs) + 1}",
                    model=model,
                    steps=steps(model),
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
                    steps=steps(model, arm_step),
                    arm=level,
                    role=default_role if level == default else "compared",
                )
            )
    return configs


def _model_arms(
    d: Decisions, s: Standard, baseline: str, *, categories: bool = True
) -> list[Config]:
    """A prediction that names the models it compares runs those models only: the constant
    first when named (each model is read against it), else the first one named."""
    arms = [a for a in (own.arm(d, s, x) for x in d.arms) if a is not None and a.factor == "model"]
    models = list(dict.fromkeys(a.id.removeprefix("model:") for a in arms)) or [baseline]
    first = next((m for m in models if m in CONSTANT), None)
    if first:
        models = [first, *(m for m in models if m != first)]
    return [
        Config(
            id=f"C{i}",
            model=m,
            steps=_steps(m, categories=categories),
            arm=f"model:{m}",
            role="baseline" if i == 1 else "compared",
        )
        for i, m in enumerate(models, 1)
    ]


#: The questions a comparison of nested sets of columns answers.
FEATURE_SET_TYPES = ("predict", "compare_methods")


def _feature_set_matrix(d: Decisions, model: str, *, categories: bool = True) -> list[Config]:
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
                steps=[*_steps(model, categories=categories), *common],
                arm=f"features:{f.id}",
                columns=list(f.columns),
                role="compared",
            )
        )
    return configs


def _ablation_matrix(d: Decisions, s: Standard, *, categories: bool = True) -> list[Config]:
    """The full pipeline (the point of reference) and, for each component named, the pipeline
    without it; every other step stays."""
    mine = (own.PREFIX + m.id for m in d.own_methods if m.kind == "model")
    model = next(mine, s.models["reference"])
    components = decide.removable(d, s)
    names = [n for a in d.arms if (n := a.removeprefix("ablation:")) in components]
    full = _steps(model, categories=categories) + [components[n]["step"] for n in names]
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
        return len(d.feature_sets) + (d.full_against_baseline and len(d.feature_sets) > 1)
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
    rules = data.constrained("split_by_group")
    group_by = sorted({c for r in rules for c in r.columns})
    together = any(
        isinstance(r.value, dict) and r.value.get("together") and set(r.columns) == set(group_by)
        for r in rules
    )
    has_time = bool(data.constrained("time_index") or data.constrained("keep_row_order"))
    sealed = level == "confirmation" and ceil.basis == "sealed_part"
    blind = level == "confirmation" and ceil.basis == "blind_all_rows"
    locked: list[Alternative] = []
    learned = ["impute_missing", "scale_numeric"]
    if _categorical(question, data, d):
        learned.insert(1, "encode_categories")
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
        for name in (a.removeprefix("ablation:") for a in d.arms):
            component = s.ablation_components.get(name)
            if component is not None and component.get("learns"):
                learned.append(f"ablation:{name}")

    if qtype in PREDICTIVE:
        if has_time and group_by and qtype != "forecast":  # a series is forecast from its own past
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
            group_together=together,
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
            group_together=together,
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
    mine = own.metrics(d).get(d.primary_metric or "")
    higher = s.higher_is_better(d.primary_metric or "") if mine is None else (
        not mine.lower_is_better
    )  # fmt: skip
    if qtype in ("describe", "cluster"):
        if d.target is None:  # nothing is compared: no side is "better"
            return rules.estimate_rule(s.interval)
        if qtype == "cluster":
            return rules.stability_rule(d.target)
        return rules.precision_rule(d.target, s.interval)
    if qtype == "explore":
        return rules.screen_rule()
    compared, reference = sides(question, d, s)
    return rules.comparison(
        sesoi=d.sesoi, higher_is_better=higher, compared=compared, reference=reference,
        groups=qtype == "compare_groups", interval=s.interval,
    )  # fmt: skip


def sides(question: QuestionFacts, d: Decisions, s: Standard) -> tuple[str, str]:
    """What a comparison compares, and with what: the words of its rule."""
    qtype = question.question_type
    if qtype == "compare_groups" and d.groups is not None:
        compared, reference = d.groups.a_label, d.groups.b_label
    elif qtype == "compare_groups" and d.exposure is not None:
        compared, reference = f"The outcome with {d.exposure.more()}", "the outcome without it"
    elif qtype == "compare_groups":  # a relation with an amount, by the study's own estimator
        written = own.estimator(d)
        amount = ", ".join(written.columns) if written and written.columns else "the exposure"
        compared, reference = f"The outcome at more of {amount}", "the outcome at less of it"
    elif d.feature_sets and qtype in FEATURE_SET_TYPES:
        compared = "Each set of columns (against the set before it)"
        reference = "the set before it (the smallest: the constant baseline)"
        if d.full_against_baseline:
            compared = "Each set of columns (against the set before it, the largest also alone)"
            reference = "the set before it (the smallest and the largest: the constant baseline)"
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


def _test(question: QuestionFacts, v: Validation) -> str:
    return tests.test_for(question.question_type, v.sealed)


def _precision(
    question: QuestionFacts, data: DataFacts, d: Decisions, agg: Aggregates | None, s: Standard
) -> Precision | None:
    qtype, z = question.question_type, float(s.defaults["z"])
    if qtype in PREDICTIVE:
        return precision.pending(LAKENS_RESOURCES)
    if agg is None:
        return None
    if qtype == "compare_groups" and agg.n_a and agg.n_b:
        if data.outcome_kind == "binary":
            p_a, p_b = agg.planned(agg.p_a, data), agg.planned(agg.p_b, data)
            hw = precision.risk_difference(
                agg.n_a, agg.n_b, p_a, p_b, z, design_effect=agg.design_effect
            )
        elif agg.sd is not None:
            hw = precision.mean_difference(
                agg.sd, agg.n_a, agg.n_b, z, design_effect=agg.design_effect
            )
        else:
            return None
        found = precision.expected(hw, d.sesoi, LAKENS_RESOURCES)
        # said with it, or every review of a live plan said it again
        note = f"{found.note} {precision.PLANNING_FIGURE}"
        if agg.icc and agg.units and agg.design_effect > 1:
            rows = agg.n_a + agg.n_b
            note += f" {precision.alike(rows, agg.units, agg.icc, agg.design_effect)}"
        return found.model_copy(update={"note": note})
    if qtype == "describe" and agg.n:
        if data.outcome_kind == "binary":
            hw = precision.proportion(agg.n, agg.p_a or 0.5, agg.design_effect, z)
        elif agg.sd is not None:
            hw = precision.mean(agg.sd, agg.n, agg.design_effect, z)
        else:
            return None
        return precision.expected(hw, d.target, LAKENS_ACCURACY)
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
                    code="STANDARD_RULE_FIXED",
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
                    code="CHANGED_SINCE_LOADED",
                    field=dev.field,
                    message=f"The deviation was written against {dev.standard_value!r} but the "
                    f"standard now gives {standard_value!r}: reload and write it again.",
                )
            )
            continue
        refused = s.deviation_problem(dev.field, dev.value)
        confirming = raw["validation"]["sealed"] or raw["validation"]["blind"]
        screens = dev.field == "validation.screening" and dev.value != "none"
        if refused is None and screens and confirming:
            why = s.data.get("deviations", {}).get("why", {})
            refused = why.get("screening", "Screening chooses on the data: never at confirmation.")
        if refused is not None:
            problems.append(
                Problem(
                    code="STANDARD_RULE_FIXED",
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


def _level_choice(level: str, asked: str | None, by: str, ceil: Ceiling) -> Choice:
    """The level of the plan, and who set it: a level code filled in or lowered is no person's."""
    why = " ".join(ceil.reasons)
    if by == "platform" and asked == "confirmation" and level == "exploration":
        why = (
            "A confirmation was asked for and this plan is an exploration. Nobody chose that, so "
            f"the confirmation stays open. {why}"
        )
    elif by == "platform":
        why = f"Filled in from the input or by default, not chosen by a person. {why}"
    return Choice(field="level", value=level, set_by=by, why=why.strip())  # type: ignore[arg-type]


def _metric(
    question: QuestionFacts, data: DataFacts, decisions: Decisions, s: Standard
) -> tuple[Decisions, Choice]:
    """The primary metric, and whose choice it is. Left out, code takes the first the standard
    offers for this question and outcome and says what else fits: the person or the assistant
    changes it, and nothing waits for it."""
    metric, by, why = decisions.primary_metric, "researcher", ""
    if metric is None:
        offered, _ = decide.offered_metrics(question.question_type, data, s, decisions)
        if offered:
            metric, by = offered[0], "platform"
            decisions = decisions.model_copy(update={"primary_metric": metric})
            others = ", ".join(m.replace("_", " ") for m in offered[1:])
            why = (
                f" Taken as the usual first choice; these fit too: {others}." if others
                else " The only measure that fits this question and outcome."
            )  # fmt: skip
    mine = own.metrics(decisions).get(metric or "")
    said = f"{mine.label}: {mine.why}" if mine else s.metric_why(metric or "")
    if decisions.exposure is not None and decisions.groups is None:
        said = said.replace("between the two groups", "with each step more of the amount")
    why = f"{said}{why}".strip()
    return decisions, Choice(field="primary_metric", value=metric, set_by=by, why=why)  # type: ignore[arg-type]


def weigh(
    question: QuestionFacts, data: DataFacts, decisions: Decisions, deviations: list[Deviation]
) -> Effect:
    """What the decisions change: many fills the first time, kept after that."""
    said = (x.model_dump_json() for x in (question, data, decisions))
    return effect_of(fill, *said, tuple(x.model_dump_json() for x in deviations))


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
    dry: DryRun | None = None,
    family_combine: FamilyCombine | None = None,
    family_reason: str | None = None,
    alpha: float | None = None,
    level_asked: Level | None = None,
    level_by: Literal["researcher", "platform"] = "researcher",
    effect: Effect | None = None,
) -> Filled:
    """The Protocol these inputs and decisions give, with every problem found. Raises
    ``DesignError`` for inputs that may not be pinned. ``dry``: the dry run
    made for this plan (``check.plan_hash`` of the fill without it), from which its precision and
    its power are read. ``family_combine``: how the hypotheses
    handed on with this one are read together, as the researcher set it for the family (the
    standard's default when None), with ``family_reason``. ``alpha``: the level of each primary test
    the study set (``design.alpha``); the standard's when None. ``level_asked``: the level the
    design's input asked for; ``level_by``: whether a person chose the level of ``decisions``.
    ``effect``: what the decisions change, worked out here when None."""
    if effect is None:
        effect = weigh(question, data, decisions, deviations or [])
    s = (standard or load()).at_level(alpha)
    decisions = _stepped(decisions, aggregates)
    decisions, metric_choice = _metric(question, data, decisions, s)
    check_pinnable(question, data)
    problems = decide.check(question, data, decisions, s)
    qtype = question.question_type

    ceil = compute_ceiling(
        question,
        data,
        _used_columns(question, data, decisions),
        outcome=decisions.outcome or data.outcome,
        exposures=decisions.exposed,
        sealed_held_by_other=sealed_held_by_other,
    )
    level = decisions.level
    limits: list[str] = []
    if qtype in ("explore", "cluster") and level == "confirmation":
        problems.append(
            Problem(
                code="EXPLORATION_ONLY",
                field="level",
                message="An exploration or a clustering stays an exploration until it is "
                "repeated on other data.",
                blocking=False,
            )
        )
        level = "exploration"
    if level == "confirmation" and ceil.level == "exploration":
        problems.append(
            Problem(
                code="LEVEL_ABOVE_CEILING",
                field="level",
                message=" ".join(ceil.reasons),
                blocking=False,
            )
        )
        level = "exploration"
    if level == "exploration":
        limits += [r for r in ceil.reasons if ceil.level == "exploration"]

    if level != decisions.level:  # lowered above, whoever chose the higher one
        level_asked, level_by = level_asked or decisions.level, "platform"

    derived = decide.roles(decisions) if qtype == "compare_groups" else {}
    adjust_for = decide.held(decisions) if qtype == "compare_groups" else []
    unclear = [c for c, r in derived.items() if r == "unclear"]
    if unclear:
        limits.append(
            f"Held equal, though the groups may have changed them: {', '.join(unclear)}. If they "
            "did, the main number misses the part of the difference that goes through them."
        )
    if decisions.sesoi_unknown:
        limits.append("No smallest difference that matters: the result gives an interval only.")
    features, left_out = predictors(question, data, decisions)
    timing_open = {c.name for c in data.columns if c.timing_open}
    assumed = [c for c in features if c in timing_open]
    if assumed and qtype in PREDICTIVE:
        limits.append(
            f"{len(assumed)} columns are used on the assumption that they are known before the "
            f"outcome, which the data stage did not confirm: {', '.join(assumed)}."
        )
    if left_out:
        limits.append(
            f"{len(left_out)} columns are left out of the main models, because the data stage did "
            f"not confirm that they are known before the outcome: {', '.join(left_out)}."
        )

    if missed := parts.not_applied(question, decisions):
        limits.append(
            f"The question is about the rows where {missed}; this plan does not apply that "
            "condition itself: unless the data hold only those rows, the result also speaks for "
            "the others."
        )
        problems.append(
            Problem(
                code="POPULATION_NOT_APPLIED",
                field="groups",
                message=f"No row is left out by {missed}. To apply it in a comparison, "
                "add the condition to both groups. Otherwise the plan states it as a limit.",
                blocking=False,
            )
        )
    limits += filter(None, [survey.unfollowed(qtype, data, decisions), survey.extra_weights(data)])

    matrix = _matrix(question, data, decisions, s)
    validation, choices = _validation(question, data, decisions, s, ceil, level)
    comparisons = _comparisons(question, decisions, matrix)
    multiplicity = "none_needed" if comparisons <= 1 else s.multiplicity(level)
    if qtype == "explore":
        multiplicity = "benjamini_hochberg"
    test = _test(question, validation)
    sensitivity = s.sensitivity(qtype, level)
    drawn = survey.drawing(data) if survey.followed(qtype, decisions) else None
    if qtype == "describe" and not (drawn or {}).get("weight") and "unweighted" in sensitivity:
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
        _level_choice(level, level_asked, level_by, ceil),
        metric_choice,
        Choice(
            field="sesoi",
            value=decisions.sesoi,
            set_by="researcher",
            why="Entered by the researcher; the standard has no default."
            if decisions.sesoi is not None
            else "The researcher answered 'I don't know'.",
        ),
        *choices,
        Choice(field="analysis.test", value=test, set_by="standard", why=tests.TESTS[test].why),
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
    if validation.tuning == "none" and "no_tuning" in analysis.sensitivity:
        # the main analysis already tunes nothing: the check beside it would be the same analysis
        kept_checks = [x for x in analysis.sensitivity if x != "no_tuning"]
        analysis = analysis.model_copy(update={"sensitivity": kept_checks})

    found = _precision(question, data, decisions, aggregates, s)

    if qtype in PREDICTIVE:
        choices.append(
            Choice(
                field="features",
                value=features,
                set_by="researcher" if decisions.features else "standard",
                why="Named by the researcher."
                if decisions.features
                else "Every usable column of the data handoff: not the outcome, not forbidden, "
                "not measured after the outcome"
                + (
                    ". The timing of these is not confirmed, and no other column is left: "
                    f"{', '.join(assumed)}."
                    if assumed
                    else ", no open timing question."
                ),
            )
        )
        if not features:
            problems.append(
                Problem(
                    code="DECISION_INVALID",
                    field="features",
                    message="No usable variable is left to predict from: name the variables, "
                    "or ask the data stage which columns are known before the outcome.",
                )
            )

    used = list(dict.fromkeys(_used_columns(question, data, decisions) + features + adjust_for))
    family = reading.family_plan(question, level, family_combine, family_reason, s)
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
    rules_of = _power_rules(analysis, family, s)
    counted = _diagnosis(
        question,
        decisions,
        s,
        matrix,
        validation,
        rules_of,
        found,
        dry,
        counts=_counts(aggregates, data),
        shape=_shape(aggregates, data, adjust_for, validation),
    )
    found, found_diagnosis, told = _rehearsed(qtype, decisions, dry, rules_of, found, counted, s)
    reads = parts.main_reads(data, decisions, features, adjust_for)
    rivals_found, rival_forks = parts.rivals(
        question,
        data,
        parts.compared(matrix, decisions, data, reads),
        decisions.rival_checks,
        adjust_for,
        reads=reads,
        left_out=(aggregates.left_out if aggregates else None) or {},
        in_doubt=(aggregates.in_doubt if aggregates else None) or {},
        main={c for c in (decisions.outcome or data.outcome, *decisions.exposed) if c},
    )
    off = {f.id: f.reason for f in decisions.forks_off}
    rival_forks = [
        f.model_copy(update={"kept": False, "reason_off": off[f.id]}) if f.id in off else f
        for f in rival_forks
    ]
    rivals_found = [  # its check is off, whoever else shares it: nothing tries it
        r.model_copy(update={"testable": False, "fork": None, "why_not": r.why_not or off[r.fork]})
        if r.fork in off and r.testable else r
        for r in rivals_found
    ]  # fmt: skip
    dag_found = parts.dag_check(
        question, decisions, decisions.outcome or data.outcome, adjust_for, data
    )
    if dag_found is not None:
        limits += dag_found.warnings
    if dag_found is not None and not dag_found.valid:
        problems.append(
            Problem(
                code="ADJUSTMENT_SET_INVALID",
                field="variables",
                message="The adjustment set does not hold against the hypothesis's causal "
                "diagram: " + dag_found.problems[0],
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
        parts.forks(
            analysis.sensitivity, data, decisions, s,
            adjust_for if question.question_type == "compare_groups" else (),
            own_estimator=own.estimator(decisions) is not None
            and (qtype != "compare_groups" or bool(decisions.exposed)),
            beside=own.beside(decisions),
            main=adjust_for if qtype == "compare_groups" else features,
            left_out=left_out,
            in_doubt=unclear,
            reads=reads,
        )
        + rival_forks
        + parts.planned(decisions)
    )  # fmt: skip
    beside = list(effect.only_beside)
    if qtype == "compare_groups" and parts.claim_of(question, decisions) != "causal":
        limits += filter(None, [parts.not_in_main(decisions, beside)])
    compared, reference = sides(question, decisions, s)
    sci, found_problems = _science(
        question, data, decisions, features, adjust_for, analysis, counted,
        aggregates, s, beside, validation.sealed,
    )  # fmt: skip
    problems += found_problems
    sci["tables"] = science.tables(
        question, data, decisions, features, adjust_for, all_forks, sci["subgroups"], s
    )
    received = parts.received(
        question, decisions, rivals_found, level, level_asked=level_asked, level_by=level_by,
    )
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
        level_asked=level_asked,
        adjust_for=adjust_for,
        only_beside=beside,
        no_effect=list(effect.no_effect),
        roles=derived,
        matrix=matrix,
        validation=validation,
        analysis=analysis,
        precision=found,
        deviations=deviations or [],
        choices=choices,
        limits=list(dict.fromkeys(limits + _not_read(received) + told)),
        statement=statement,
        execution=_execution(qtype, level, s),
        estimand=parts.estimand(
            question, data, decisions, matrix, validation, level, s, adjust_for
        ),
        variables=parts.variables(
            data, decisions, features, adjust_for, derived, validation, left_out,
            beside,
        ),
        strategy=parts.strategy(data, decisions, ceil, level, validation, used),
        if_then=parts.if_then(
            question,
            data,
            s,
            own.estimator(decisions) is not None,
            amount=decisions.groups is None,
        ),  # fmt: skip
        dry_run=dry,
        diagnosis=found_diagnosis,
        forks=all_forks,
        rivals=rivals_found,
        received=received,
        dag_check=dag_found,
        margins=parts.margins(question, decisions, decisions.primary_metric, found_diagnosis),
        readings=reading.readings(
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
        figures=reading.figures(
            question,
            data.outcome_kind,
            decisions.primary_metric,
            analysis.rule,
            all_forks,
            s,
            adjusted=bool(adjust_for) and decisions.groups is not None,
            subgroups=bool(decisions.subgroups),
        ),
        family=family,
        **sci,
    )
    return Filled(protocol=protocol, problems=problems)


def _shape(
    agg: Aggregates | None, data: DataFacts, adjust_for: list[str], v: Validation
) -> list[float] | None:
    """The outcome's quantiles when the power of a difference of two means is simulated: a
    continuous outcome, no column adjusted for, independent rows, groups the counts know."""
    if agg is None or not agg.outcome_quantiles or data.outcome_kind != "continuous":
        return None
    if adjust_for or v.group_by or not agg.n_a or not agg.n_b or min(agg.n_a, agg.n_b) < 2:
        return None
    return agg.outcome_quantiles


def _counts(agg: Aggregates | None, data: DataFacts) -> dict[str, Any]:
    """The counts a comparison's half-width is computed from: never a relation to the outcome
    (the share of the outcome is pooled over both groups)."""
    if agg is not None and agg.n:  # a relation with an amount: its precision is the rehearsal's
        return {"n": agg.n, **({"icc": agg.icc} if agg.icc else {})}
    if agg is None or not agg.n_a or not agg.n_b:
        return {}
    found: dict[str, Any] = {"n_a": agg.n_a, "n_b": agg.n_b}
    if agg.sd is not None:
        found["sd"] = agg.sd
        if agg.outcome_quantiles:  # the rows the shape was read on: the exploration rows
            explored = data.rows - (data.sealed.rows if data.sealed is not None else 0)
            found["shape_rows"] = agg.share_rows or explored or None
    elif agg.p_a is not None:
        found["pooled_share"] = agg.p_a
        found["planning_share"] = round(agg.planned(agg.p_a, data), 6)
    if agg.design_effect != 1.0:
        found["design_effect"] = agg.design_effect
    if agg.icc:
        found["icc"] = agg.icc
    return found


def _rehearsed(
    qtype: str, d: Decisions, dry: DryRun | None, rules_of: dict[str, Any],
    found: Precision | None, power: Diagnosis, s: Standard,
) -> tuple[Precision | None, Diagnosis, list[str]]:  # fmt: skip
    """The precision and the power of a comparison of groups or of a description, read from the
    method that will answer once the dry run rehearsed it (its own half-width, not the one of the
    counts), and the limits that gives. A method that misses more than it should is a limitation of
    the plan, never a stop."""
    if dry is None or dry.status != "passed":
        return found, power, []
    told = ("MAIN_NOT_COMPUTED", "SHUFFLED_OUTCOME_SCORES")
    limits = [f.message for f in dry.problems if f.code in told]
    if qtype not in ("compare_groups", "describe"):
        return found, power, limits
    main = "own" if own.estimator(d) is not None else "platform"
    seen = dry.calibration.get(main) or {}
    half = check.half_width(seen)
    if not half:
        return found, power, limits
    counts, rows = dict(power.inputs), seen.get("rows")
    answered = counts.get("n") or counts.get("n_a", 0) + counts.get("n_b", 0)
    if rows and answered:  # rehearsed at the size of the sealed rows, maybe answered on others
        half = float(f"{half * (rows / answered) ** 0.5:.3g}")
    note = (
        f"Read from the rehearsal of the main method on {rows} rows whose outcome was made up: "
        "the median half-width of its own interval."
    )
    if missed := check.worst(seen):
        said = (
            f"The main method's interval left out the truth in {missed['missed']:.0%} of its "
            "rehearsals, "
            f"where {100 * s.alpha:g}% is meant: it is narrower than it should be on rows "
            "like these."
        )
        note, limits = f"{note} {said}", [*limits, said]
    if qtype == "describe":
        expected = precision.expected(half, d.target, LAKENS_ACCURACY)
        power = Diagnosis(
            method="analytic", se=round(half / float(s.defaults["z"]), 6),
            inputs={**counts, "half_width": half, "target": d.target}, note=note,
        )  # fmt: skip
    else:
        expected = precision.expected(half, d.sesoi, LAKENS_RESOURCES)
        if power.method != "simulated" or main == "own":
            inputs = {**counts, "half_width": half, "rehearsed_rows": rows}
            power = diagnose.analytic(
                half, z=float(s.defaults["z"]), sesoi=d.sesoi, inputs=inputs, **rules_of
            ).model_copy(update={"note": note})
    return expected.model_copy(update={"note": f"{expected.note} {note}"}), power, limits


def _power_rules(analysis: Analysis, family: FamilyPlan | None, s: Standard) -> dict[str, Any]:
    """How the power of this test is read: at the level its family gives it, for the comparisons
    the plan makes."""
    rules = s.data["diagnosis"]
    return {
        "alpha": float(s.alpha if family is None or family.alpha is None else family.alpha),
        "target": s.power_target,
        "margins": [float(m) for m in rules["margins"]],
        "comparisons": analysis.comparisons,
        "multiplicity": analysis.multiplicity,
    }


def _diagnosis(
    question: QuestionFacts,
    d: Decisions,
    s: Standard,
    matrix: list[Config],
    v: Validation,
    rules_of: dict[str, Any],
    found: Precision | None,
    dry: DryRun | None,
    *,
    counts: dict[str, Any] | None = None,
    shape: list[float] | None = None,
) -> Diagnosis:
    """The power step, from the counts (a comparison of groups, a description) or from the dry run
    (a comparison of models). ``counts``: the group sizes and the spread the half-width came from,
    shown with it so a reader can redo it."""
    qtype = question.question_type
    if qtype in ("cluster", "explore"):
        return diagnose.not_applicable()
    if qtype == "describe":
        if found is None or found.half_width is None:
            return diagnose.pending(rules_of["alpha"])
        return Diagnosis(
            method="analytic",
            se=round(found.half_width / float(s.defaults["z"]), 6),
            inputs={"half_width": found.half_width, "target": d.target, **(counts or {})},
            note=found.note,
        )
    if qtype == "compare_groups":
        if shape and counts:
            return diagnose.simulated(
                shape,
                int(counts["n_a"]),
                int(counts["n_b"]),
                sesoi=d.sesoi,
                inputs=dict(counts),
                seed=int(s.execution["seed_base"]),
                base=float(s.alpha),
                rows=counts.get("shape_rows"),
                **rules_of,
            )
        if found is None or found.half_width is None:
            return diagnose.pending(rules_of["alpha"]).model_copy(update={"inputs": counts or {}})
        return diagnose.analytic(
            found.half_width,
            z=float(s.defaults["z"]),
            sesoi=d.sesoi,
            inputs={"half_width": found.half_width, **(counts or {})},
            **rules_of,
        )
    if v.sealed:
        band = s.data["diagnosis"].get("rehearsal_band", {})
        rehearsal = dry.rehearsal if dry is not None else {}
        made = diagnose.from_rehearsal(
            rehearsal,
            sesoi=d.sesoi,
            inflation=float(band.get("ordered" if rehearsal.get("ordered") else "random", 1)),
            **rules_of,
        )
        return made or diagnose.pending(rules_of["alpha"])
    baseline = next((c.id for c in matrix if c.role == "baseline"), None)
    compared = [c.id for c in matrix if c.role == "compared"]
    twin = dry.twin_folds if dry is not None else {}
    if not twin or baseline is None or not compared or not d.primary_metric:
        return diagnose.pending(rules_of["alpha"])
    differences = diagnose.fold_differences(twin, baseline, compared, d.primary_metric)
    return diagnose.from_twin(differences, alpha=rules_of["alpha"]) or diagnose.pending(
        rules_of["alpha"]
    )


def _science(
    question: QuestionFacts,
    data: DataFacts,
    d: Decisions,
    features: list[str],
    adjust_for: list[str],
    analysis: Analysis,
    diagnosis: Diagnosis,
    agg: Aggregates | None,
    s: Standard,
    beside: list[str],
    sealed: bool,
) -> tuple[dict[str, Any], list[Problem]]:
    """The parts of a statistical analysis plan beyond the core (``science``), and what they
    stop."""
    outcome = d.outcome or data.outcome
    uses: dict[str, str] = {}
    if outcome:
        uses[outcome] = "outcome"
    for c in d.exposed:
        uses.setdefault(c, "group")
    for c in adjust_for:
        uses.setdefault(c, "adjust")
    for c in features:
        uses.setdefault(c, "feature")
    problems: list[Problem] = []
    missing = science.missing_plan(
        question, d, uses, agg.missing if agg else None, s, agg.complete if agg else None, sealed
    )
    drawn = parts.claim_of(question, d) == "causal"
    found_balance, two = None, question.question_type == "compare_groups" and d.groups is not None
    if two and (agg is None or agg.balance is not None):
        held = {c: "beside" for c in beside} | {v.column: "out" for v in d.variables}
        held |= {c: "main" for c in adjust_for}
        when = {v.column: {"yes": "before", "no": "after"}.get(v.before) for v in d.variables}
        found_balance = science.balance(held, when, agg.balance if agg else None, s, drawn=drawn)
    sd = agg.sd if agg else None
    baseline = agg.p_a if agg else None
    e_plan = science.e_value_plan(
        question, data.outcome_kind, d.sesoi, diagnosis.detectable, baseline, sd, s
    )
    if drawn or d.groups is None:  # no confounder is left to measure; no two groups to weigh
        e_plan = None
    size = science.sample_size(
        question,
        data.outcome_kind,
        agg.n if agg else None,
        science.parameters_of(features, agg.levels if agg else None),
        baseline,
        s,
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
        if bad:
            problems.append(
                Problem(
                    code="SUBGROUP_INVALID",
                    field="subgroups",
                    message=f"The subgroup {g.column} {bad}: a subgroup must be known before time "
                    "zero.",
                )
            )
    counted = (agg.subgroup_levels if agg else None) or {}
    for column, n in counted.items():
        if n > science.LEVELS:
            problems.append(
                Problem(
                    code="SUBGROUP_INVALID",
                    field="subgroups",
                    message=f"The subgroup {column} takes {n} values and is read in "
                    f"{science.LEVELS} at most, so it will give no number: name a column that "
                    "puts them in a few groups, or leave it out.",
                    blocking=False,
                )
            )
    subgroups = science.subgroup_plan(question, d, s, sealed, counted)
    found = {
        "missing": missing,
        "balance": found_balance,
        "e_value": e_plan,
        "sample_size": size,
        "subgroups": subgroups,
        "estimator": science.estimator(question, data, d, adjust_for, analysis.test, s),
    }
    return found, problems


def _execution(qtype: str, level: str, s: Standard) -> ExecutionContract:
    """What Execution must hold to: predictions scored by the platform, the code checked against
    the Protocol, the environment fingerprinted, the budgets of the standard, and at confirmation
    a re-check with seeds never used."""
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


def _not_read(received: list[Any]) -> list[str]:
    """The limit of a plan that could not be read against its question."""
    if any(r.kind == "question" and r.state == "limit" for r in received):
        return [parts.NOT_READ[0].upper() + parts.NOT_READ[1:] + "."]
    return []
