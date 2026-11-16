"""Hard rules stated in the engine prompt, each with the code that enforces it.

``tests/unit/test_prompt_rules.py`` asserts every phrase is in the prompt and every ``check``
resolves. ``check`` is ``module:function`` under ``logos_experiment_design``. A rule marked
``content`` is a judgment of the model that code cannot verify; the prompt gives it as guidance.

``METHOD_CARDS`` records, for each contract item, what the published standards behind it ask and
whether code enforces it (``check``), only advises it (``guidance``), does it differently
(``different``) or does not do it (``missing``). The test asserts that every contract item has a
card and that every ``check`` resolves to a function.
"""

from logos_engine.harness.rules import Boundary, MethodCard, Requirement, Rule

ENGINE = (
    Rule(
        "the contrast levels must be labels it returned",
        "releases:label_problems",
    ),
    Rule(
        "lock_plan is refused until ask_comparison has run",
        "tools.comparison:comparison_pending",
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
        "For a claim that is not causal, the covariates of the program are exactly the default "
        "covariates and the columns added",
        "items:check_adjustment",
    ),
    Rule(
        "a claim that is not causal whose family compares three or more exposure levels (anova, "
        "kruskal) takes no covariates",
        "items:check_adjustment",
    ),
    Rule(
        "Code refuses an addition without that request",
        "covariates:addition_problems",
    ),
    Rule(
        "it is an instrument and adjusting for it can add bias",
        "covariates:limitation_texts",
    ),
    Rule(
        "a covariate the hypothesis stage named is ignored",
        "covariates:apply_defaults",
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
    Rule("is refused with the findings", "engine:harness_spec"),
    Rule(
        "A node that is a column of the dictionary is marked measured.",
        "science.dag:dag_problems",
    ),
    Rule("goes in barred_confounders: code", "tools.dag:barred_reason"),
    Rule("code refuses set_dag and", "tools.dag:_unplaced_problem"),
    Rule(
        "A barred confounder is stated in the plan and the estimate then says association only.",
        "tools.dag:limitations",
    ),
    Rule(
        "Code warns of an instrument in the adjustment set",
        "science.dag:instrument_warnings",
    ),
    Rule(
        "code states in the plan that the target trial emulation does not hold",
        "tools.dag:limitations",
    ),
    Rule(
        "intercurrent.strategy is one of treatment_policy, hypothetical, composite_variable, "
        "while_on_treatment, principal_stratum, or no_event_recorded",
        "tools.estimands:estimand_problems",
    ),
    Rule(
        "the Methodologist reads it against the time order of the exposure",
        "content",
    ),
    Rule(
        "lock_plan is refused until it has run",
        "tools.prior:prior_pending",
    ),
    Rule(
        "call record_premortem once before lock_plan",
        "tools.premortem:premortem_pending",
    ),
    Rule(
        "lock_plan is refused until confirm_timing has run",
        "tools.timing:timing_pending",
    ),
    Rule(
        "lock_plan is refused until the covariate set is locked and every hypothesis has a "
        "rehearsal of its current program",
        "tools.tiers:tiers_pending",
    ),
    Rule(
        "rehearse is refused before lock_covariates",
        "tiered_lock:rehearse",
    ),
    Rule(
        "choose_model_form is refused before lock_covariates, before a rehearsal of the current "
        "program, and for a family off the menu",
        "tiered_lock:choose_model_form",
    ),
    Rule(
        "A change of the covariates after lock_covariates is a problem that blocks lock_plan",
        "tiered_lock:covariate_problems",
    ),
    Rule(
        "are reserved names that code adds: a fork of yours may not take them",
        "tools.robustness:entry_problems",
    ),
    Rule(
        "no fork name of yours may start with timing_",
        "tools.robustness:entry_problems",
    ),
    Rule(
        "every column outside the planned set that relates to the exposure, and at most "
        "max_questions others, strongest relation with the exposure first",
        "tools.timing:_record",
    ),
    Rule(
        "A recorded timing answer binds the diagram on every snapshot",
        "tools.dag:_answer_problems",
    ),
    Rule(
        "A confounder the hypothesis names that the researcher said the exposure could have "
        "changed is ruled out",
        "tools.dag:ruled_out_confounders",
    ),
    Rule(
        "On a snapshot with a timeline code refuses the call while a program's family does not "
        "adjust",
        "timing:unplaced_problems",
    ),
    Rule(
        "A column outside the planned set that stays unconfirmed also goes into the fork "
        "timing_unconfirmed_set",
        "timing:unconfirmed_fork",
    ),
    Rule(
        "A not-knowing holds the claim at an association",
        "timing:claim_ceiling",
    ),
    Rule("set_robustness refuses a note that leaves one out", "tools.robustness:_uncited_missing"),
    Rule(
        "A floor or ceiling finding on an outcome is a limitation code states in the plan",
        "plan:floor_ceiling_limitations",
    ),
    Rule(
        "a smaller spread gap would, if the real spread were that much larger, take the power "
        "below min_power",
        "science.label:label_limits",
    ),
    Rule(
        "the diagnosed power is the twin's power scaled down by the variance",
        "science.noncentrality:collinearity_entry",
    ),
    Rule(
        "Code refuses a waiver when the researcher typed no refusal",
        "programs:waiver_problems",
    ),
    Rule(
        "may not enter a program unless its population has a filter on the context column",
        "programs:unit_problems",
    ),
    Rule(
        "The unit_breaks item is red until then, and its reason names the column and the break",
        "programs:break_problems",
    ),
    Rule(
        "code keeps it and the plan states it as a limitation",
        "items:keep_unit_breaks",
    ),
    Rule(
        "pass waived_units with an entry {name, reason} for the column",
        "programs:unit_waiver_problems",
    ),
    Rule(
        "must be one that clusters its standard errors by that unit",
        "programs:cluster_problems",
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
    Rule("A fallback that names the program's own family is", "programs:problems"),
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
    Rule(
        "The kinds instrument and researcher both need a recorded reply",
        "tools.decision:_confirm_margin",
    ),
    Rule("the kind literature takes no typed sesoi", "tools.decision:literature_value"),
    Rule("the kind literature is refused", "tools.decision:_kind_problems"),
    Rule(
        "The convention is refused on a raw column whose tails are heavy",
        "tools.decision:_tail_reason",
    ),
    Rule(
        "divided by the released spread of the exposure",
        "tools.decision:_log_odds_convention",
    ),
    Rule("the margin is the convention itself", "tools.decision:capped_correlation"),
    Rule("the kind instrument is kept with a limitation", "plan:_rule"),
    Rule(
        "The kind convention takes no sesoi: code releases the spread of the outcome",
        "tools.decision:convention_value",
    ),
    Rule(
        "A no is refused; then propose the researcher's own value with the kind researcher",
        "tools.decision:_confirm_convention",
    ),
    Rule(
        "the kinds researcher and instrument are refused until the researcher has declined",
        "tools.decision:_convention_first",
    ),
    Rule("the direction equals the hypothesis's prediction", "tools.decision:rule_problems"),
    Rule(
        "The label is exploratory exactly when run_diagnosis names a label limit: the diagnosed "
        "power at the SESOI is below min_power",
        "tools.decision:rule_problems",
    ),
    Rule(
        "the researcher has said they already looked at the data or an earlier run on this file "
        "unsealed the same claim",
        "workspace:seen_limits",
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
        "gives the decision rule of each hypothesis it diagnoses the label the diagnosis allows",
        "tools.diagnosis:settle_label",
    ),
    Rule(
        "Code allows it only when two different programs of that hypothesis failed on the twin",
        "tools.aside:aside_problem",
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
        "The negative control is no key, no outcome, no near copy of an outcome, not the "
        "exposure, not in the adjustment set, no known cause of the exposure",
        "tools.robustness:control_problem",
    ),
    Rule(
        "the confounding E-value sensitivity analysis for a causal claim",
        "tools.robustness:entry_problems",
    ),
    Rule("a complete-case note", "tools.robustness:entry_problems"),
    Rule("a fork cannot widen the population", "tools.robustness:_widened"),
    Rule(
        "Code adds two comparison forks, no_adjustment and wide_adjustment, to every hypothesis "
        "whose family adjusts for covariates",
        "adjustment:comparison_forks",
    ),
    Rule(
        "Code adds a third fork, trim_exposure, to a hypothesis whose exposure is one numeric "
        "scale column",
        "adjustment:trim_fork",
    ),
    Rule(
        "when the run has no split they read every row with no population",
        "releases:relations_args",
    ),
    Rule(
        "When your repair of the design diagnosis ends, code itself sets aside with the same "
        "effect each hypothesis whose current program is the second one that does not compute",
        "items:set_aside_undiagnosed",
    ),
    Rule(
        "set_aside refuses it and code never sets it aside",
        "tools.aside:aside_problem",
    ),
    Rule("is not met; make the program cheaper", "items:check_design_diagnosis"),
    Rule(
        "each hypothesis maps the variables of its program to the validation columns",
        "tools.validation:validation_problems",
    ),
    Rule(
        "A harmonisation with no pair and no recorded absence is not an answer",
        "items:check_external_validation",
    ),
    Rule(
        "records one forecast for every hypothesis of the plan before lock_plan",
        "items:check_forecasts",
    ),
    Rule("the probability, from 0.01 to 0.99", "tools.forecast:forecast_problems"),
    Rule(
        "a one-line reason of at most 240 characters",
        "tools.forecast:forecast_problems",
    ),
    Rule("After the lock no tool changes the plan.", "guards:locked_guard"),
    Rule("lock_plan is the researcher's action.", "guards:lock_guard"),
)


LEVELS = ("must", "should")
STATUSES = ("check", "guidance", "different", "missing")
#: derive: code sets the value and no model text enters it. bound: the value is restricted to a
#: closed set, a length or a shape; whether it is right is not tested. check: code tests the value
#: against evidence in the workspace. judge: only a reviewer reads it, and a finding is not a
#: rejection.
CONTROLS = ("derive", "bound", "check", "judge")

#: The steps of the Causal Roadmap, in its order. Petersen and van der Laan 2014, "Causal models and
#: learning from data" (Epidemiology 25(3):418-426, doi:10.1097/EDE.0000000000000078): specify the
#: knowledge of the system as a causal model, the observed data and their link to it, and the target
#: causal quantity; assess identifiability; commit to a statistical model and estimand; estimate;
#: interpret. Dang et al. 2023, "A causal roadmap for generating high-quality real-world evidence"
#: (J Clin Transl Sci 7, doi:10.1017/cts.2023.635): causal question, causal model and causal
#: estimand; observed data; identifiability; statistical estimand; statistical model and estimator;
#: sensitivity analysis. Their seventh step, comparing whole analytic designs, has no card here: a
#: run plans one design. Each method card names the one step its contract item serves.
ROADMAP = (
    "question_and_causal_model",
    "causal_estimand",
    "observed_data",
    "identifiability",
    "statistical_estimand",
    "estimation",
    "sensitivity_analysis",
    "interpretation",
)

# Levels. ICH E9 R1, TARGET, the Gamble guideline, STROBE and TARMOS word what they ask with
# "should", or give a list of items to address: that is their own level and it is "should" here.
# ICH E9 R1 alone says "it is required" of one thing (that the strategy for an intercurrent event
# is unambiguous); that requirement is "must". Hernan and Robins 2016 write that a successful
# emulation "requires" a proper time zero; that is read as "must". The ADEMP paper says that
# dependence between simulated repetitions must be avoided; that is "must". Where a standard gives
# no level (VanderWeele 2019 is a proposal, the Van den Akker template is a list of questions, the
# ADEMP checklist is a list of steps), a requirement is "must" when breaking it can change a
# conclusion and "should" otherwise; those levels are ours, not the standard's, and each assigned
# "must" is marked "(level assigned)" in the comment above it.
#
# Fit. Every standard was written for another field or another object. ICH E9 R1 and Gamble were
# written for clinical trials, TARGET and target trial emulation for observational studies that
# emulate a randomised trial with follow-up, TARMOS for health cohorts, STROBE for reports of
# observational studies, ADEMP for simulation studies that compare statistical methods, and the
# Van den Akker template for psychology. This stage plans the analysis of one existing table of a
# student's research. Each card is an adaptation, and a requirement that does not carry over says
# so in its status.
#
# Sources. Read in full text: ICH E9 R1 (the PDF), TARGET (the published statement with its
# checklist), Hernan and Robins 2016, VanderWeele 2019, Gamble 2017 (the PDF with its item
# table), the Van den Akker template, Morris 2019, TARMOS (the preprint) and the STROBE
# cross-sectional checklist.

_ESTIMAND_GUIDE = "ICH E9 R1 estimands and sensitivity analysis (2019), adapted"
_ESTIMAND_GUIDE_SOURCE = (
    "https://database.ich.org/sites/default/files/E9-R1_Step4_Guideline_2019_1203.pdf"
)
_TARGET = "TARGET (Cashin 2025), adapted"
_TARGET_SOURCE = "https://doi.org/10.1001/jama.2025.13350"
_TTE = "Target trial emulation (Hernan and Robins 2016), adapted"
_TTE_SOURCE = "https://doi.org/10.1093/aje/kwv254"
_VANDERWEELE = "Principles of confounder selection (VanderWeele 2019), adapted"
_VANDERWEELE_SOURCE = "https://doi.org/10.1007/s10654-019-00494-6"
_GAMBLE = "Content of statistical analysis plans (Gamble 2017), adapted"
_GAMBLE_SOURCE = "https://doi.org/10.1001/jama.2017.18556"
_VDA = "Preregistration of secondary data analysis (Van den Akker 2021), adapted"
_VDA_SOURCE = "https://doi.org/10.15626/MP.2020.2625"
_ADEMP = "ADEMP simulation studies (Morris 2019), adapted"
_ADEMP_SOURCE = "https://doi.org/10.1002/sim.8086"
_TARMOS = "TARMOS (Lee 2021), adapted"
_TARMOS_SOURCE = "https://arxiv.org/abs/2004.14066"
_STROBE = "STROBE cross-sectional checklist, adapted"
_STROBE_SOURCE = (
    "https://www.strobe-statement.org/download/strobe-checklist-cross-sectional-studies-pdf"
)

METHOD_CARDS = (
    # ICH E9 R1, A.3.3: the attributes of an estimand are the treatment condition and its
    # alternative, the population, the variable and a population-level summary. The attributes
    # carry no modal verb of their own; the summary "should be specified". "Treatment" becomes a
    # measured exposure here, which need not be a well-defined intervention.
    MethodCard(
        "estimands",
        _ESTIMAND_GUIDE,
        _ESTIMAND_GUIDE_SOURCE,
        (
            # (level assigned)
            Requirement(
                "Specify the treatment condition of interest and the alternative it is compared "
                "with: the exposure with a pair of levels, or one unit of a numeric exposure.",
                "must",
                "check",
                "tools.estimands:estimand_problems",
            ),
            # (level assigned)
            Requirement(
                "State the population the estimand is about, in words.",
                "must",
                "check",
                "tools.estimands:estimand_problems",
            ),
            # (level assigned)
            Requirement(
                "Specify the variable to be obtained for each unit: the outcome of the "
                "hypothesis, on the scale the estimand names.",
                "must",
                "check",
                "tools.estimands:estimand_problems",
            ),
            Requirement(
                "Specify a population-level summary of the variable that gives a basis for "
                "comparison between the conditions: an effect measure from the closed list that "
                "a family fitting the outcome and exposure can estimate.",
                "should",
                "check",
                "tools.estimands:estimand_problems",
            ),
            # E9 R1 A.3.2: "it is required that the choices of strategy are unambiguously clear
            # once the estimand is constructed". Its own word is "required". A single-wave table
            # seldom records an event after the exposure, so a sixth value, no_event_recorded,
            # stands for a table that records none; its note gives the reason. The estimand holds
            # one strategy for all the events after the exposure, not one per event.
            Requirement(
                "Name one of the five strategies (treatment policy, hypothetical, composite "
                "variable, while on treatment, principal stratum) for the events after the "
                "exposure, or state with a reason that the table records none; a named strategy "
                "makes the choice unambiguous.",
                "must",
                "check",
                "tools.estimands:estimand_problems",
            ),
            Requirement(
                "Define the estimand before the method of estimation is chosen.",
                "should",
                "check",
                "tools.program:_set",
            ),
        ),
        roadmap="causal_estimand",
        consumers=(
            "wire:experiment_design.plan/v1.hypotheses",
            "logos_execution.report.judge:_claim_id",
            "logos_execution.report.records:_scope",
        ),
    ),
    # TARGET, items 6 and 7: the checklist covers observational studies that emulate a parallel
    # group, individually randomised trial with adjustment for baseline confounders. Its items
    # "should be reported in sufficient detail and clarity". Here they apply to a causal claim
    # only. Items 8 to 15 and 17 to 21 are reporting items of the writing stage.
    MethodCard(
        "protocols",
        _TARGET,
        _TARGET_SOURCE,
        (
            Requirement(
                "Specify the target trial a causal claim emulates: the eligibility criteria, "
                "treatment strategies, assignment, follow-up, outcome and causal contrast "
                "(items 6a to 6f). The code checks that each field is present.",
                "should",
                "check",
                "tools.protocol:protocol_problems",
            ),
            Requirement(
                "Describe the assumptions that identify each causal estimand, including the "
                "assumptions about baseline confounding (item 6g).",
                "should",
                "different",
                "the protocol has one free-text assumptions field per hypothesis, checked only "
                "to be non-empty; the confounding the adjustment cannot block is written by "
                "code from the diagram into the plan (tools.dag:limitations)",
            ),
            Requirement(
                "Describe how each component of the target trial was operationalised with the "
                "data (items 7a to 7h).",
                "should",
                "different",
                "the protocol holds one column, the target; how each component maps to the data "
                "is the program (filters, exposure levels, outcome, covariates), built by code "
                "and not linked to the protocol text, so no target and emulation pair exists",
            ),
            Requirement(
                "Clarify that follow-up starts at the time of assignment and say when it ends "
                "(items 6d and 7d).",
                "should",
                "different",
                "a cross-sectional table has no follow-up; the follow-up field is free text, and "
                "code writes a limitation that time zero cannot be shown when the dictionary "
                "does not put the exposure before the outcome (tools.dag:limitations)",
            ),
            Requirement(
                "Discuss the differences between the target trial and its emulation and the "
                "plausibility of the assumptions, including baseline confounding (item 16).",
                "should",
                "different",
                "code writes fixed limitations into the plan (residual confounding, an "
                "instrument in the adjustment set, a time zero the data cannot show, and that "
                "the emulation does not hold); the differences in eligibility, strategies and "
                "assignment are not compared",
            ),
        ),
        roadmap="causal_estimand",
        consumers=(
            "wire:experiment_design.plan/v1.hypotheses",
            "logos_execution.report.result_package:_specification",
        ),
    ),
    # Hernan and Robins 2016 write for observational analyses of existing data that emulate a
    # trial. The paper gives no modal verb for the protocol components; for time zero it says
    # that a successful emulation "requires a proper definition of time zero of follow-up".
    MethodCard(
        "protocols",
        _TTE,
        _TTE_SOURCE,
        (
            Requirement(
                "State a time zero of follow-up for a causal claim, and state in the plan when "
                "the dictionary does not put the exposure before the outcome, so the table does "
                "not show it. Code checks that the field is present and writes the limitation.",
                "must",
                "check",
                "tools.protocol:protocol_problems",
            ),
            Requirement(
                "Define time zero as the point at which eligibility is met and assignment is "
                "made, before the outcomes are counted. Code cannot judge free text: the "
                "Methodologist reviews the stated time zero against the time order of the "
                "exposure.",
                "must",
                "guidance",
                "",
            ),
        ),
        roadmap="causal_estimand",
        consumers=(
            "wire:experiment_design.plan/v1.hypotheses",
            "logos_execution.report.result_package:_gates",
        ),
    ),
    # VanderWeele 2019 proposes a practical approach and uses no modal verb. The summary
    # principle: control for each covariate that causes the exposure, the outcome or both;
    # "exclude from this set any variable known to be an instrumental variable"; and include a
    # proxy for an unmeasured common cause.
    MethodCard(
        "adjustment",
        _VANDERWEELE,
        _VANDERWEELE_SOURCE,
        (
            # (level assigned)
            Requirement(
                "Control for each covariate that is a cause of the exposure, of the outcome, or "
                "of both.",
                "must",
                "different",
                "the stage asks for a causal diagram and an adjustment set that blocks every "
                "backdoor path (science.dag:backdoor_problems), which is a stronger demand than "
                "the disjunctive cause criterion and needs more knowledge of the causes; a cause "
                "of the outcome alone that blocks no path is not required. Code adds a default: "
                "every column the timeline confirms comes before the exposure, no key and no near "
                "copy of the outcome (covariates:apply_defaults), is a candidate; the diagram "
                "decides which of them enter the set, and neither the relation with the exposure "
                "nor the relation with the outcome picks a column",
            ),
            # (level assigned)
            Requirement(
                "Do not adjust for a variable on the path from the exposure to the outcome: "
                "refuse a descendant of the exposure in the adjustment set.",
                "must",
                "check",
                "science.dag:backdoor_problems",
                "stages/experiment-design/tests/unit/science/test_dag.py::test_mediator_is_refused",
            ),
            # (level assigned)
            Requirement(
                "Exclude from the adjustment set any variable known to be an instrument.",
                "must",
                "different",
                "code finds an adjustment node that causes the exposure and reaches the outcome "
                "only through it and writes a warning into the plan "
                "(science.dag:instrument_warnings), and for every default covariate "
                "related to the exposure it writes the same caution without a diagram "
                "(covariates:limitation_texts); the set is not refused, because the "
                "diagram is the agent's and the researcher's reading and the standard excludes "
                "only a variable known to be an instrument, so the plan states the warning and "
                "leaves the call to the researcher",
            ),
            Requirement(
                "Include as a covariate a proxy for an unmeasured common cause of the exposure "
                "and the outcome.",
                "should",
                "missing",
                "the diagram may declare an unmeasured common cause as residual confounding and "
                "the plan states it, but no check looks for a measured proxy of it",
            ),
            Requirement(
                "When the exposure and a covariate are assessed at the same time, treat the "
                "covariate with care: it may be affected by the exposure, and confounding and "
                "mediation cannot be told apart.",
                "should",
                "missing",
                "a confirmed order on the timeline refuses a variable recorded after the outcome "
                "(tools.protocol:protocol_problems); no check looks at a covariate recorded at "
                "the same time as the exposure",
            ),
        ),
        roadmap="identifiability",
        consumers=(
            "wire:experiment_design.plan/v1.hypotheses",
            "logos_execution.report.figures:_dag",
            "logos_execution.report.claims:failed_musts",
        ),
    ),
    # Hernan and Robins 2016: random assignment is emulated by adjusting for baseline
    # confounders, and with too little information on them the emulation of the assignment
    # fails. No modal verb; the level is ours.
    MethodCard(
        "adjustment",
        _TTE,
        _TTE_SOURCE,
        (
            # (level assigned)
            Requirement(
                "Adjust for the baseline confounders needed for exchangeability: an adjustment "
                "set that leaves a backdoor path open is refused unless the unmeasured cause is "
                "declared as residual confounding.",
                "must",
                "check",
                "science.dag:backdoor_problems",
                "stages/experiment-design/tests/unit/science/test_dag.py"
                "::test_an_unmeasured_confounder_locks_only_when_it_is_declared_as_residual",
            ),
            # (level assigned)
            Requirement(
                "Say that the emulation fails where the data lack the confounders or time zero: "
                "the plan states that the target trial emulation does not hold and that the "
                "estimate is an adjusted association.",
                "must",
                "check",
                "tools.dag:limitations",
            ),
        ),
        roadmap="identifiability",
        consumers=(
            "wire:experiment_design.plan/v1.hypotheses",
            "logos_execution.report.claims:failed_musts",
        ),
    ),
    # ICH E9 R1, A.5.1: an aligned estimator "should be implemented" and key assumptions
    # should be stated with the estimand.
    MethodCard(
        "programs",
        _ESTIMAND_GUIDE,
        _ESTIMAND_GUIDE_SOURCE,
        (
            Requirement(
                "Implement a method of estimation aligned with the estimand: the family of the "
                "main program produces the estimand's effect measure.",
                "should",
                "check",
                "programs:measure_problems",
            ),
            Requirement(
                "State the key assumptions of the estimator together with the estimand.",
                "should",
                "missing",
                "the plan names the family and its covariates; no assumption of the family "
                "is rendered",
            ),
        ),
        roadmap="estimation",
        consumers=(
            "wire:experiment_design.plan/v1.hypotheses",
            "logos_execution.programs:slots",
            "logos_analysis.registry.contract:CONTRACTS",
        ),
    ),
    # Gamble: the guideline recommends "a minimum set of items that should be addressed and
    # included in SAPs". It was written for the final analyses of late-phase randomised trials.
    # Items 26 and 27 cover outcomes and analysis methods.
    MethodCard(
        "programs",
        _GAMBLE,
        _GAMBLE_SOURCE,
        (
            Requirement(
                "State the analysis method and how the effect is presented (item 27a): the "
                "registry family and the effect measure of each hypothesis.",
                "should",
                "check",
                "items:check_programs",
            ),
            Requirement(
                "Define each outcome, with the calculation or transformation that derives it "
                "(items 26b and 26c).",
                "should",
                "check",
                "programs:problems",
            ),
            Requirement(
                "State any adjustment for covariates (item 27b).",
                "should",
                "check",
                "programs:problems",
            ),
            Requirement(
                "Define the analysis population, including the complete cases (item 20).",
                "should",
                "check",
                "programs:problems",
            ),
            Requirement(
                "Name the methods used to check the assumptions of the analysis (item 27c).",
                "should",
                "missing",
                "the diagnostics are run and judged by the execution stage; the plan does not "
                "name them",
            ),
            Requirement(
                "Give the alternative methods to use if the distributional assumptions do not "
                "hold (item 27d).",
                "should",
                "different",
                "a program declares a fallback for non-convergence only "
                "(programs:problems); no fallback answers a violated distributional assumption",
            ),
            Requirement(
                "Name the statistical packages used for the analyses (item 31).",
                "should",
                "missing",
                "the program hash pins the program; neither the plan nor the preregistration "
                "names the software or its version",
            ),
        ),
        roadmap="statistical_estimand",
        consumers=(
            "wire:experiment_design.plan/v1.hypotheses",
            "logos_execution.programs:slots",
            "logos_experiment_design.report.render:render_sap",
        ),
    ),
    # Van den Akker: the template asks 25 questions and lets the author use as many as needed.
    # Question 19 asks for the statistical model of each hypothesis; question 23 for the plan if
    # an assumption fails or the model does not converge.
    MethodCard(
        "programs",
        _VDA,
        _VDA_SOURCE,
        (
            Requirement(
                "Describe the statistical model that tests each hypothesis: its type and its "
                "specification (question 19).",
                "should",
                "check",
                "items:check_programs",
            ),
            Requirement(
                "Say what happens if the data violate assumptions or the model does not "
                "converge (question 23).",
                "should",
                "different",
                "a declared fallback switches when the main program does not converge "
                "(programs:problems); a violated assumption has no plan",
            ),
        ),
        roadmap="estimation",
        consumers=("wire:experiment_design.plan/v1.hypotheses", "logos_execution.programs:slots"),
    ),
    # Van den Akker question 19 asks for the statistical model; a column recorded in two units
    # across a cut gives one slope over two scales, so the plan filters it, leaves it out or
    # states the break as a limitation.
    MethodCard(
        "unit_breaks",
        _VDA,
        _VDA_SOURCE,
        (
            Requirement(
                "Specify the model so that no column enters on two units of measurement: filter "
                "the population on the context column of a unit break, or leave the column out "
                "(question 19).",
                "should",
                "check",
                "items:check_unit_breaks",
            ),
        ),
        roadmap="statistical_estimand",
        consumers=(
            "logos_experiment_design.report.render:render_sap",
            "logos_experiment_design.tools.lock:open_problems",
        ),
    ),
    # Van den Akker: question 20 asks for a predicted or minimum effect size of interest;
    # question 22 for the criteria of inference; question 4 for hypotheses that are specific,
    # testable and directional where they predict a direction.
    MethodCard(
        "decision_rules",
        _VDA,
        _VDA_SOURCE,
        (
            Requirement(
                "Specify the minimum effect size of interest for each effect tested, with its "
                "source (question 20).",
                "should",
                "check",
                "tools.decision:rule_problems",
            ),
            Requirement(
                "State the direction of a directional hypothesis (question 4).",
                "should",
                "check",
                "tools.decision:rule_problems",
            ),
            Requirement(
                "State the criteria used to make inferences: the information used, the cut-offs, "
                "the direction of each test, and how several hypotheses are accounted for "
                "(question 22).",
                "should",
                "check",
                "items:check_decision_rules",
            ),
        ),
        roadmap="interpretation",
        consumers=(
            "wire:experiment_design.plan/v1.hypotheses",
            "logos_execution.report.judge:judge",
            "logos_execution.judging:judge_results",
        ),
    ),
    MethodCard(
        "decision_rules",
        _GAMBLE,
        _GAMBLE_SOURCE,
        (
            Requirement(
                "State the testing framework (superiority, equivalence or non-inferiority) and "
                "which comparisons use it (item 12).",
                "should",
                "different",
                "the framework is the direction of the hypothesis: greater than, less than, "
                "different from, or approximately zero for equivalence "
                "(tools.decision:rule_problems); non-inferiority is not offered",
            ),
            Requirement(
                "State the level of significance (item 16).",
                "should",
                "check",
                "plan:assemble",
            ),
            Requirement(
                "Describe the adjustment for multiplicity and how the type 1 error is "
                "controlled (item 17): one primary hypothesis, reported first, and the Holm "
                "correction (Holm 1979) across all hypotheses of the family, whatever their order.",
                "should",
                "check",
                "report.structure:structure_problems",
            ),
            Requirement(
                "Give the rationale for the adjustment for multiplicity (item 17).",
                "should",
                "missing",
                "the plan prints the rule and the power level of every hypothesis (alpha divided "
                "by the family size) but not why the Holm correction was chosen",
            ),
        ),
        roadmap="interpretation",
        consumers=(
            "wire:experiment_design.plan/v1.family_structure",
            "logos_execution.report.judge:judge",
        ),
    ),
    # ICH E9 R1, A.5.2: the assumptions of the main estimator should be documented, one or more
    # analyses on the same estimand should be pre-specified, and a structured approach that does
    # not alter several aspects at once is desirable.
    MethodCard(
        "robustness",
        _ESTIMAND_GUIDE,
        _ESTIMAND_GUIDE_SOURCE,
        (
            Requirement(
                "Pre-specify at least one sensitivity analysis for the main estimator of each "
                "estimand: at least one fork of the main program, and for a causal claim the "
                "confounding E-value.",
                "should",
                "check",
                "tools.robustness:entry_problems",
            ),
            Requirement(
                "Focus each sensitivity analysis on the same estimand as the main analysis.",
                "should",
                "different",
                "a fork may change the family and so the effect measure on purpose "
                "(programs:measure_problems checks only the main program), and the plan does "
                "not tell a sensitivity analysis from a supplementary one",
            ),
            Requirement(
                "Specify the change in assumptions that each alternative analysis makes, rather "
                "than altering several aspects at once.",
                "should",
                "different",
                "each fork carries a free-text change and code refuses a fork that changes "
                "nothing (tools.robustness:entry_problems); code does not compute which fields "
                "differ, and a fork may change several",
            ),
            Requirement(
                "Document the statistical assumptions that underpin the main estimator.",
                "should",
                "missing",
                "the plan renders the family, not the assumptions of the family",
            ),
            Requirement(
                "Run a sensitivity analysis in respect of missing data, defined for the estimand.",
                "should",
                "missing",
                "the missing-data entry is fixed to complete cases with a free-text note "
                "(tools.robustness:entry_problems); no planned analysis varies the missing-data "
                "assumption",
            ),
        ),
        roadmap="sensitivity_analysis",
        consumers=(
            "wire:experiment_design.plan/v1.robustness",
            "logos_execution.programs:slots",
            "logos_execution.judging:judge_results",
        ),
    ),
    # TARGET, items 7h and 14: for each causal estimand, describe the additional analyses that
    # assess the sensitivity of the results to the choices of operationalisation, assumptions and
    # analysis. It applies to a causal claim.
    MethodCard(
        "robustness",
        _TARGET,
        _TARGET_SOURCE,
        (
            Requirement(
                "Describe the additional analyses that assess the sensitivity of each causal "
                "estimate to the operationalisation, the assumptions and the analysis (item "
                "7h.ii): the forks and the confounding E-value.",
                "should",
                "check",
                "items:check_robustness",
            ),
        ),
        roadmap="sensitivity_analysis",
        consumers=("wire:experiment_design.plan/v1.robustness", "logos_execution.programs:slots"),
    ),
    # TARMOS step 1b: say how the missing data will be addressed, informed by the most plausible
    # cause; its question 3: a sensitivity analysis on the missingness mechanism, because "it is
    # important to explore the robustness of the scientific conclusions to the assumptions". The
    # framework was written for health cohorts and offers complete records or multiple
    # imputation.
    MethodCard(
        "robustness",
        _TARMOS,
        _TARMOS_SOURCE,
        (
            Requirement(
                "Specify in the analysis plan how the missing data will be addressed, with the "
                "reason (step 1b).",
                "should",
                "check",
                "tools.robustness:entry_problems",
            ),
            Requirement(
                "State in the analysis plan how the missing data are handled and that a "
                "sensitivity analysis runs when the share of incomplete rows passes the limit "
                "of the execution stage's missing-data setting (step 1b).",
                "should",
                "check",
                "report.render:_robustness_lines",
            ),
            Requirement(
                "Judge whether a complete records analysis gives valid inference, from the "
                "amount of missing information and its likely mechanism (question 1 of step "
                "1b).",
                "should",
                "different",
                "the strategy is fixed to complete cases; the note on the mechanism is free "
                "text that no code judges, and no step weighs the share of missing information",
            ),
            Requirement(
                "Plan a sensitivity analysis on the missingness mechanism (question 3 of step 1b).",
                "should",
                "missing",
                "no fork varies the missingness mechanism and no family imputes or weights",
            ),
        ),
        roadmap="sensitivity_analysis",
        consumers=(
            "wire:experiment_design.plan/v1.robustness",
            "logos_execution.judging:judge_results",
        ),
    ),
    # ADEMP (Morris 2019) was written for simulation studies that evaluate statistical methods.
    # Here one simulation, the design diagnosis of one program on a twin, shows what the plan can
    # detect. The checklist steps carry no modal verb of their own. The paper says that
    # simulation studies "will often involve more than one data-generating mechanism to ensure
    # coverage of different scenarios".
    MethodCard(
        "design_diagnosis",
        _ADEMP,
        _ADEMP_SOURCE,
        (
            Requirement(
                "Use more than one data-generating mechanism to cover different scenarios.",
                "should",
                "missing",
                "one mechanism: a twin built from the released aggregates with the effect "
                "planted at the SESOI; no scenario varies the sample size, the tails or a "
                "relation of a covariate to the outcome",
            ),
            # (level assigned)
            Requirement(
                "Define the estimand of the simulation: plant an effect whose population value "
                "equals the smallest effect of interest.",
                "must",
                "check",
                "items:check_design_diagnosis",
            ),
            Requirement(
                "Evaluate the method that will be used: the diagnosis runs the exact program "
                "of the plan, and a changed program, SESOI or direction makes it stale.",
                "should",
                "check",
                "plan:current_diagnosis",
            ),
            # (level assigned)
            Requirement(
                "List the performance measures: bias, interval coverage, power and the "
                "false-positive rate, each held to a limit.",
                "must",
                "check",
                "items:check_design_diagnosis",
            ),
            # (level assigned)
            Requirement(
                "Choose the number of repetitions so that the Monte Carlo standard error of the "
                "key performance measures is acceptable.",
                "must",
                "different",
                "the number is a fixed minimum in the settings (power_reps), not derived from a "
                "target error, so the diagnosis of every hypothesis ends inside the stage's "
                "time; the label carries the Monte Carlo error instead: a power within "
                "power_mcse_factor errors of min_power forces the label exploratory "
                "(science.label:label_limits)",
            ),
            Requirement(
                "Compute and report the Monte Carlo standard error of each performance estimate.",
                "should",
                "different",
                "power and bias carry one; coverage and the false-positive rate do not",
            ),
            Requirement(
                "Count the repetitions that return no estimate and explore them.",
                "should",
                "different",
                "the computed and the attempted repetitions are both recorded and shown; no "
                "limit bounds the failures and nothing explores them "
                "(items:check_design_diagnosis)",
            ),
            # The paper's own word for dependence between repetitions is that it must be
            # avoided.
            Requirement(
                "Keep the random numbers of the repetitions independent.",
                "must",
                "check",
                "science.diagnosis:_seed",
            ),
            Requirement(
                "Store the state of the random number generator at the start of each repetition.",
                "should",
                "different",
                "no state is stored; each stream and repetition seeds from the golden seed, "
                "the stream and the index, so a run is recomputable (science.diagnosis:_seed)",
            ),
            Requirement(
                "Describe the simulation with the ADEMP structure and a rationale for each choice.",
                "should",
                "different",
                "the render gives the results, the twin's fidelity and a closed-form cross-"
                "check; it states neither the aims nor the mechanism that generates the twin",
            ),
            Requirement(
                "Publish the code that runs the simulation.",
                "should",
                "guidance",
                "",
            ),
        ),
        roadmap="estimation",
        consumers=(
            "wire:experiment_design.plan/v1.design_diagnosis",
            "logos_execution.report.judge:realised_power",
            "logos_execution.data.rehearsal:_release",
        ),
    ),
    # Van den Akker question 21: present the power at the smallest effect size of interest, using
    # the sample size left after missing data and outliers.
    MethodCard(
        "design_diagnosis",
        _VDA,
        _VDA_SOURCE,
        (
            Requirement(
                "Present the statistical power available to detect the smallest effect size of "
                "interest, at the number of rows left for the confirmation (question 21).",
                "should",
                "check",
                "items:check_design_diagnosis",
            ),
        ),
        roadmap="estimation",
        consumers=(
            "wire:experiment_design.plan/v1.design_diagnosis",
            "logos_execution.report.judge:realised_power",
        ),
    ),
    MethodCard(
        "design_diagnosis",
        _GAMBLE,
        _GAMBLE_SOURCE,
        (
            Requirement(
                "Give references for the nonstandard statistical methods (item 32a).",
                "should",
                "missing",
                "the plan cites no source for the twin or for the planted effect",
            ),
        ),
        roadmap="estimation",
        consumers=(
            "wire:experiment_design.plan/v1.design_diagnosis",
            "logos_execution.data.lockcheck:golden_hash",
        ),
    ),
    # Van den Akker question 24: decisions that evaluate the strength or reliability of the
    # focal test, such as replication and out-of-sample checks.
    MethodCard(
        "external_validation",
        _VDA,
        _VDA_SOURCE,
        (
            Requirement(
                "Plan the replication of each focal test on a validation source, with the "
                "columns paired as the dataset stage paired them, after the primary analysis "
                "(question 24). It applies only where a validation source exists.",
                "should",
                "check",
                "items:check_external_validation",
            ),
        ),
        roadmap="interpretation",
        consumers=(
            "wire:experiment_design.plan/v1.external_validation",
            "logos_execution.judging:validate_externally",
        ),
    ),
    # Brier 1950 defined the mean squared difference between a stated probability and the outcome
    # (1 if it happened, 0 if not) as a measure of the accuracy of a probability forecast. The
    # paper gives no modal verb for recording a forecast; the levels are ours.
    MethodCard(
        "forecasts",
        "Verification of forecasts expressed in terms of probability (Brier 1950), adapted",
        "https://doi.org/10.1175/1520-0493(1950)078%3C0001:VOFEIT%3E2.0.CO;2",
        (
            Requirement(
                "State each forecast as a probability that an event happens, before the event: "
                "one probability that the verdict of each hypothesis is supported, with a "
                "one-line reason, kept in the lock.",
                "should",
                "check",
                "items:check_forecasts",
            ),
            Requirement(
                "Score each forecast against the outcome with the squared difference. The "
                "execution stage scores it after the results are opened, by code.",
                "should",
                "different",
                "the scoring is done by the execution stage, not by this stage; a verdict that is "
                "inconclusive or not computed is not scored",
            ),
        ),
        roadmap="interpretation",
        consumers=(
            "wire:experiment_design.lock/v1.forecasts",
            "logos_execution.report.student_loops:forecast_scores",
            "logos_execution.report.render:_forecast_lines",
        ),
    ),
    # ICH E9 R1, A.6: the protocol and the analysis plan should pre-specify the estimator
    # aligned with the primary estimand and a suitable sensitivity analysis; a change to the
    # estimand should usually be reflected through an amendment of the protocol.
    MethodCard(
        "lock",
        _ESTIMAND_GUIDE,
        _ESTIMAND_GUIDE_SOURCE,
        (
            Requirement(
                "Pre-specify, for each estimand, the aligned estimator and a suitable "
                "sensitivity analysis before the analysis.",
                "should",
                "check",
                "tools.lock:lock_refusal",
            ),
            Requirement(
                "Reflect a change to the estimand through an amendment of the protocol.",
                "should",
                "different",
                "after the lock no action changes the plan (guards:locked_guard); a change is a "
                "deviation that the execution stage records, not an amendment",
            ),
        ),
        roadmap="estimation",
        consumers=(
            "wire:experiment_design.lock/v1.spec_hash",
            "logos_execution.data.lockcheck:problems",
        ),
    ),
    # TARGET item 18: state whether, when and where the protocol was registered.
    MethodCard(
        "lock",
        _TARGET,
        _TARGET_SOURCE,
        (
            Requirement(
                "State whether, when and where the study protocol was registered (item 18).",
                "should",
                "different",
                "the lock pins the plan, the programs and the golden outputs by hash and records "
                "the time (plan:lock_for); no external registry holds it and the plan has no "
                "registration number",
            ),
        ),
        roadmap="estimation",
        consumers=(
            "wire:experiment_design.lock/v1.spec_hash",
            "logos_execution.data.lockcheck:problems",
        ),
    ),
    # Gamble items 1 to 6: the administrative information of the plan.
    MethodCard(
        "lock",
        _GAMBLE,
        _GAMBLE_SOURCE,
        (
            Requirement(
                "Refer to the version of the protocol the plan applies to (item 3): the "
                "snapshot version, the split digest and the hashes of the programs.",
                "should",
                "check",
                "plan:lock_for",
            ),
            Requirement(
                "Give the plan a version number with dates (item 2).",
                "should",
                "different",
                "the version is always 1 and only the lock carries a date (plan:lock_for)",
            ),
            Requirement(
                "Keep the revision history of the plan with a justification and the timing of "
                "each revision (item 4).",
                "should",
                "different",
                "only a change of the SESOI is kept, with the power seen at the time "
                "(tools.decision:_revisions); no reason is recorded and no other change is",
            ),
            Requirement(
                "Name the contributors and sign the plan (items 5 and 6).",
                "should",
                "different",
                "the researcher's approval locks the plan and the lock records the literal "
                "researcher (tools.lock:LOCKED_BY); the person is not named and the plan does "
                "not say that an agent drafted it",
            ),
        ),
        roadmap="estimation",
        consumers=(
            "wire:experiment_design.lock/v1.snapshot_version",
            "logos_execution.data.lockcheck:problems",
        ),
    ),
    # Van den Akker question 18 asks what the authors know about the dataset that may bear on
    # the analysis, for every author. It is the template's reason to exist for secondary data.
    MethodCard(
        "lock",
        _VDA,
        _VDA_SOURCE,
        (
            # (level assigned) The template asks it of every author; a run has one researcher.
            Requirement(
                "State the prior knowledge of the data that the planning agents had: every "
                "aggregate released to them is logged and listed in the preregistration, and "
                "none relates a variable to an outcome (question 18).",
                "must",
                "check",
                "releases:log_release",
            ),
            # (level assigned)
            Requirement(
                "State what the researcher has already seen of the data (question 18): a "
                "pinned question before the lock records their reply in the plan and the "
                "preregistration; without a reply the plan states that it is not recorded.",
                "must",
                "check",
                "tools.prior:prior_pending",
            ),
            Requirement(
                "Give a rationale for each hypothesis (question 4).",
                "should",
                "missing",
                "the preregistration prints the statement, role, label and claim type, not the "
                "evidence trail",
            ),
            Requirement(
                "Name and describe the dataset, say how open it is, how it can be accessed and "
                "when it was downloaded (questions 5 to 9).",
                "should",
                "missing",
                "the render prints the pinned hash, the dataset ids and the row counts",
            ),
            Requirement(
                "State the unit of analysis (question 13).",
                "should",
                "missing",
                "the dataset card holds the unit of observation; the render does not print it",
            ),
            Requirement(
                "State whether outliers are removed and how (question 15), and whether sampling "
                "weights exist and how they are used (question 16).",
                "should",
                "missing",
                "the render says neither; the cleaning recipe belongs to the dataset stage",
            ),
            Requirement(
                "List the publications and working papers that use the dataset (question 17).",
                "should",
                "missing",
                "no field holds them",
            ),
            Requirement(
                "Describe the exploration planned beyond the confirmatory tests, or say that "
                "the paper will mark it (question 25).",
                "should",
                "missing",
                "the execution stage explores after the unsealing and labels it; the "
                "preregistration is silent on it",
            ),
        ),
        roadmap="estimation",
        consumers=(
            "wire:experiment_design.plan/v1.hypotheses",
            "logos_execution.report.render:_prior_knowledge_step",
            "logos_execution.report.claims:failed_musts",
        ),
    ),
    # STROBE: a "Checklist of items that should be included in reports". The stage builds the
    # paper rehearsal of the checklist from the plan.
    MethodCard(
        "lock",
        _STROBE,
        _STROBE_SOURCE,
        (
            Requirement(
                "Give every item of the checklist a place in the report: a plan item maps to a "
                "field of the plan, a result item waits for the execution stage. The code "
                "checks that each mapped field is filled, not that it answers the item.",
                "should",
                "check",
                "report.rehearsal:rehearsal_problems",
            ),
            Requirement(
                "Describe the analytical methods that take account of the sampling strategy "
                "(item 12d), the methods for subgroups and interactions (item 12b), the "
                "handling of quantitative variables (item 11) and the efforts to address bias "
                "(item 9).",
                "should",
                "different",
                "the rehearsal maps 12d to the sampling split, 12b to the forks, 11 to the "
                "metric of the decision rule and 9 to the negative control, which answer other "
                "questions than the items ask",
            ),
            Requirement(
                "Give the unadjusted and the confounder-adjusted estimates (item 16a).",
                "should",
                "missing",
                "no planned unadjusted estimate exists; the main results table has one row per "
                "hypothesis",
            ),
        ),
        roadmap="interpretation",
        consumers=("logos_execution.report.strobe:strobe_coverage",),
    ),
)


# The boundary map: where a model's output enters the analysis plan, and what controls it. A
# field may have several rows. A row says what the code does today, including what it leaves open.
BOUNDARIES = (
    Boundary("id", "derive", "plan:assemble"),
    Boundary("version", "derive", "plan:assemble"),
    Boundary("pinned", "derive", "plan:assemble"),
    Boundary("hypotheses", "derive", "plan:assemble"),
    Boundary("not_studied", "derive", "plan:assemble"),
    # The reasons are the researcher's own lines, split by code; an agent passes no text.
    Boundary("premortem", "derive", "workspace:premortem_of"),
    # Code writes every entry from the settings; the agent passes no text into the tree.
    Boundary("if_then", "derive", "if_then:build"),
    Boundary("open_gaps", "derive", "workbench.state:gaps_of"),
    Boundary("set_aside", "derive", "plan:assemble"),
    Boundary("set_aside", "check", "tools.aside:aside_problem"),
    Boundary("hypotheses.claim_type", "derive", "plan:_hypothesis"),
    Boundary("hypotheses.role", "derive", "plan:_hypothesis"),
    Boundary("hypotheses.origin", "derive", "plan:_hypothesis"),
    Boundary("hypotheses.outcome_requirements", "derive", "plan:_hypothesis"),
    Boundary("hypotheses.floor_ceiling_limitations", "derive", "plan:floor_ceiling_limitations"),
    Boundary("hypotheses.sensitivity_requests", "derive", "plan:sensitivity_requests_for"),
    Boundary("hypotheses.population_limitations", "derive", "prelude:prelude_inputs"),
    # Only the researcher's recorded reply enters; an agent's text is never a reply.
    Boundary("hypotheses.prior_knowledge", "derive", "workspace:prior_knowledge_of"),
    # Only the researcher's recorded reply, or an order the timeline confirms for every column of
    # the planned set, confirms the timing; the status is stored beside the forks of the plan.
    Boundary("robustness.timing_confirmed", "derive", "timing:timing_of"),
    Boundary("robustness.timing_source", "derive", "timing:timing_of"),
    Boundary("robustness.timing_unconfirmed", "derive", "timing:unconfirmed_columns"),
    # Code derives how far a claim can go from the pair and the confirmed order; no model sets it.
    Boundary("robustness.claim_ceiling", "derive", "timing:claim_ceiling"),
    # Code requires every field, the intercurrent strategy from the five named ones, a contrast
    # that fits the exposure's type and released labels, and variables that are the hypothesis's.
    # The effect measure must be one a registry family fitting the variables can produce. The
    # researcher approves the call. Whether the population words describe the right people is
    # not tested; the Methodologist reads them.
    Boundary("hypotheses.estimand", "check", "tools.estimands:estimand_problems"),
    Boundary("hypotheses.estimand", "judge", "the Methodologist: estimand"),
    Boundary("hypotheses.estimand.effect_measure", "check", "tools.estimands:_unreachable"),
    Boundary("hypotheses.estimand.intercurrent", "bound", "tools.estimands:estimand_problems"),
    # The fields of the claim type must be present and no exposure or covariate may be measured
    # after the outcome. The text of each field is the agent's and is not tested; the
    # Methodologist reads the time zero of a causal claim.
    Boundary("hypotheses.protocol", "bound", "tools.protocol:protocol_problems"),
    Boundary("hypotheses.protocol", "judge", "the Methodologist: design"),
    # Code runs d-separation on the diagram the agent draws: acyclic, measured nodes in the
    # dictionary, no descendant of the exposure in the set, every backdoor path blocked, every
    # confounder of the hypothesis drawn as a cause of both, and the program's covariates equal
    # the set. The edges are the agent's belief; no code tests them against the data, and the
    # Methodologist looks for a collider or a mediator that the checks missed.
    Boundary("hypotheses.dag.adjustment_set", "check", "tools.dag:dag_issues"),
    Boundary("hypotheses.dag.adjustment_set", "check", "items:check_adjustment"),
    Boundary("hypotheses.dag.adjustment_set", "judge", "the Methodologist: design"),
    Boundary("hypotheses.dag.edges", "check", "tools.dag:dag_issues"),
    Boundary("hypotheses.dag.limitations", "derive", "tools.dag:limitations"),
    # The family must fit the variables, the levels must be released labels, a population
    # requirement of the snapshot must be a filter, and the program must compute on the twin.
    # Whether the family is the best choice among those that fit is not tested.
    Boundary("hypotheses.program", "check", "programs:problems"),
    Boundary("hypotheses.program", "check", "items:check_programs"),
    Boundary("hypotheses.tail_choices", "check", "items:tail_problems"),
    Boundary("hypotheses.waived_covariates", "check", "programs:waiver_problems"),
    # Code chooses the default covariates from the dictionary labels and the table's bars and states
    # the choice, the candidates left out and the names an agent gave that were ignored. A
    # column added at the researcher's request needs words they typed; it must be measured before
    # the exposure and no key.
    Boundary("hypotheses.added_covariates", "check", "covariates:addition_problems"),
    Boundary("hypotheses.covariate_notes", "derive", "covariates:limitation_texts"),
    # Code computes the variance inflation factor of the default covariates and the exposure from
    # the data host and lists each factor above the limit; no outcome is read, nothing is dropped.
    Boundary("hypotheses.collinearity", "derive", "collinearity:plan_entry"),
    # The label must equal what the current diagnosis allows (power against min_power and its
    # recorded limits). Before a diagnosis exists the label is not tested.
    Boundary("hypotheses.label", "check", "tools.decision:rule_problems"),
    Boundary("hypotheses.label_reason", "derive", "plan:label_reason"),
    Boundary("hypotheses.decision_rule", "check", "tools.decision:rule_problems"),
    Boundary("hypotheses.decision_rule.alpha", "derive", "plan:_rule"),
    Boundary("hypotheses.decision_rule.metric", "derive", "plan:_rule"),
    # The margin. A literature source must name a card the hypothesis cites; an instrument
    # source needs a numeric ordered outcome on its own scale; a researcher source needs a
    # recorded reply that states the same number; a convention is computed by code and a typed
    # number is refused.
    Boundary(
        "hypotheses.decision_rule.sesoi_source_kind", "check", "tools.decision:_kind_problems"
    ),
    # The number must be above zero and inside the bounds of its metric. A literature source is
    # accepted only when code reads a published correlation of a cited card and computes the number
    # from it; a typed number is refused, as the hand-off holds no card text to find it in. An
    # instrument source is asked of the researcher like a researcher source; with nobody present
    # the plan states a limitation.
    Boundary("hypotheses.decision_rule.sesoi", "check", "tools.decision:rule_problems"),
    # The unit of the margin and the smallest effect the diagnosed power detects come from code.
    Boundary("hypotheses.decision_rule.sesoi_unit", "derive", "plan:margin_unit"),
    Boundary("hypotheses.decision_rule.mde", "derive", "plan:_rule"),
    # The words are only tested for presence; the Methodologist checks that the rule matches
    # its source.
    Boundary("hypotheses.decision_rule.sesoi_source", "bound", "tools.decision:rule_problems"),
    Boundary("hypotheses.decision_rule.sesoi_source", "judge", "the Methodologist: decision_rule"),
    Boundary("hypotheses.decision_rule.direction", "check", "tools.decision:rule_problems"),
    Boundary("hypotheses.interpretation", "derive", "report.interpretation:interpretation"),
    # The forks are registry programs checked like the main one; the negative control must be
    # a dictionary column that is no outcome; a causal claim needs the sensitivity analysis. The
    # missing-data note is only tested for presence.
    Boundary("robustness", "check", "tools.robustness:entry_problems"),
    Boundary("robustness", "check", "items:check_robustness"),
    # Every number comes from the simulation on the twin; the agent only requests it.
    Boundary("design_diagnosis", "derive", "tools.diagnosis:_diagnose_one"),
    Boundary("design_diagnosis", "check", "items:check_design_diagnosis"),
    # The column map is checked against the snapshot's harmonisation pairs.
    Boundary("external_validation", "check", "tools.validation:validation_problems"),
    Boundary("figure_slots", "derive", "report.figures:figure_slots"),
    Boundary("family_structure", "derive", "report.structure:family_structure"),
    Boundary("family_structure", "check", "report.structure:structure_problems"),
)
