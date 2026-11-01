"""Hard rules stated in the engine prompt, each with the code that enforces it.

``tests/unit/test_prompt_rules.py`` asserts every phrase is in the prompt and every ``check``
resolves. ``check`` is ``module:function`` under ``logos_experiment_design``. A rule marked
``content`` is a judgment of the model that code cannot verify; the prompt gives it as guidance.
"""

from typing import NamedTuple


class Rule(NamedTuple):
    phrase: str
    check: str


ENGINE = (
    Rule(
        "the contrast levels must be labels it returned",
        "releases:label_problems",
    ),
    Rule(
        "the effect_measure must be one it lists for the hypothesis",
        "tools.estimands:estimand_problems",
    ),
    Rule(
        "a categorical exposure takes [reference, comparison], two different levels",
        "tools.estimands:estimand_problems",
    ),
    Rule(
        "A causal claim has no exposure or covariate measured after the outcome",
        "tools.protocol:protocol_problems",
    ),
    Rule(
        "every causal claim has a diagram (set_dag)",
        "tools.dag:dag_issues",
    ),
    Rule(
        "blocks every backdoor path from the exposure to the outcome",
        "science.dag:backdoor_problems",
    ),
    Rule(
        "The covariates of the program are exactly the adjustment set.",
        "items:check_adjustment",
    ),
    Rule(
        "The diagram draws every confounder the hypothesis names",
        "science.dag:confounder_problems",
    ),
    Rule("the outcome descends from the exposure", "science.dag:effect_problems"),
    Rule(
        "name it in residual_confounders and code states the residual confounding in the plan",
        "science.dag:backdoor_problems",
    ),
    Rule(
        "Code warns of an instrument in the adjustment set",
        "science.dag:instrument_warnings",
    ),
    Rule(
        "A variable that a population filter holds at one value is not a covariate",
        "tools.program:constant_covariate_problems",
    ),
    Rule(
        "needs a log transform or a tail_choices entry of set_program",
        "items:tail_problems",
    ),
    Rule("only registry families exist", "programs:problems"),
    Rule(
        "call show_levels for a categorical variable before you name a reference level",
        "releases:level_problems",
    ),
    Rule("Never filter on an outcome", "programs:problems"),
    Rule("every other family has no covariates", "programs:problems"),
    Rule("compare exactly two exposure levels", "releases:exposure_level_problems"),
    Rule(
        "A categorical exposure on a two-level family needs reference_level, equal to the "
        "estimand's reference level",
        "programs:problems",
    ),
    Rule(
        "logistic regression and Fisher exact need event_level",
        "programs:problems",
    ),
    Rule("Never binarize the exposure", "programs:_relabelled"),
    Rule("prefer few covariates", "content"),
    Rule(
        "Every plan requirement of the snapshot on a program variable that is no outcome becomes "
        "a population filter",
        "programs:problems",
    ),
    Rule(
        "Every population requirement of the snapshot's question map",
        "programs:problems",
    ),
    Rule("declare a not_converged fallback", "programs:problems"),
    Rule("A family that needs a number as the outcome refuses a column", "programs:problems"),
    Rule("needs a column whose labels are numbers", "programs:_word_scales"),
    Rule("The estimand's log outcome needs a log transform of the outcome.", "programs:problems"),
    Rule("set_program refuses another family", "programs:measure_problems"),
    Rule(
        "sesoi_source should describe the value on that metric",
        "content",
    ),
    Rule("the SESOI lies strictly inside them", "tools.decision:rule_problems"),
    Rule("The SESOI is above zero and states its source", "tools.decision:rule_problems"),
    Rule(
        "sesoi_source_kind is one of literature, instrument, researcher or convention",
        "tools.decision:_kind_problems",
    ),
    Rule(
        "The kind literature needs a sesoi_card_id of a card the hypothesis cites",
        "tools.decision:_kind_problems",
    ),
    Rule(
        "The kind instrument needs an outcome that is an ordered or bounded numeric scale",
        "tools.decision:instrument_problem",
    ),
    Rule("The kind researcher needs a recorded reply", "tools.decision:_kind_problems"),
    Rule(
        "The kind convention takes no sesoi: code computes a generic small effect",
        "tools.decision:convention_value",
    ),
    Rule("the direction equals the hypothesis's prediction", "tools.decision:rule_problems"),
    Rule(
        "The label is exploratory exactly when run_diagnosis names a label limit: the diagnosed "
        "power at the SESOI is below min_power",
        "tools.decision:rule_problems",
    ),
    Rule(
        "it clears min_power by less than power_mcse_factor Monte Carlo errors",
        "science.label:label_limits",
    ),
    Rule(
        "has a spread that differs from the release by more than twin_sd_max",
        "science.label:label_limits",
    ),
    Rule(
        "A new SESOI, a new direction or a new program needs a new diagnosis.",
        "plan:current_diagnosis",
    ),
    Rule("at least one fork per hypothesis that computes on the twin", "items:check_robustness"),
    Rule(
        "a negative control that is a dictionary column and no outcome of any hypothesis",
        "tools.robustness:entry_problems",
    ),
    Rule(
        "the confounding E-value sensitivity analysis for a causal claim",
        "tools.robustness:entry_problems",
    ),
    Rule("a complete-case note", "tools.robustness:entry_problems"),
    Rule("a fork cannot widen the population", "tools.robustness:_widened"),
    Rule("refuses a second population of an outcome", "tools.diagnosis:_second_population"),
    Rule("is not met; make the program cheaper", "items:check_design_diagnosis"),
    Rule(
        "each hypothesis maps the variables of its program to the validation columns",
        "tools.validation:validation_problems",
    ),
    Rule("After the lock no tool changes the plan.", "guards:locked_guard"),
    Rule("lock_plan is the researcher's action.", "guards:lock_guard"),
)
