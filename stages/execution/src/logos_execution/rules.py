"""Hard rules stated in the engine prompt, each with the code that enforces it.

``tests/unit/test_prompt_rules.py`` asserts every phrase is in the prompt and every ``check``
resolves. ``check`` is ``module:function`` under ``logos_execution``. A rule marked ``content`` is
a judgment of the model that code cannot verify; the prompt gives it as guidance.
"""

from logos_engine.harness.rules import Boundary, MethodCard, Requirement, Rule

ENGINE = (
    Rule(
        "When the power of the design at the analysed rows is below the floor of the plan, the run "
        "ends in code as a blind end.",
        "branches:follow",
    ),
    Rule(
        "A merge of sparse levels changes the program as the plan's rule states.",
        "branches:merge_of",
    ),
    Rule("A scan already in the ledger is refused.", "tools.exploration:_same_scan"),
    Rule(
        "Right after the unseal, code screens the table without a choice of yours.",
        "screening:screen_exposures",
    ),
    Rule(
        "It holds the false discovery rate at scan_fdr across all its tests (Benjamini-Hochberg)",
        "data.screen:screen",
    ),
    Rule(
        "A pair the plan already tests is listed, never a candidate.",
        "data.screen:plan_pairs",
    ),
    Rule(
        "When adjusting also for up to five other columns tied to both sides at least halves "
        "the estimate of a pair, code says so and the reserve and validation tests adjust for "
        "them too",
        "data.screen:attenuation",
    ),
    Rule(
        "Code proposes every other pair under that level with an effect above scan_margin "
        "standard deviations of the outcome as a candidate while the settings leave room, and "
        "you cannot drop one.",
        "screening:screen_exposures",
    ),
    Rule(
        "an entry of the envelope with an error is repaired with rerun_program; a posted result "
        "is final.",
        "tools.unseal:_rerun",
    ),
    Rule(
        "request_unseal opens the results once the lock holds and the confirmatory analysis is "
        "computed; a problem of the rehearsal or a program found before is a stated gap.",
        "tools.unseal:unseal_refusal",
    ),
    Rule("A flag never changes a verdict; it bears on the claim.", "report.grade:grade"),
    Rule(
        "A causal claim whose identification is fragile (its robustness value is not larger than "
        "the partial R2 bound of the strongest measured covariate) has a limit that bears on the "
        "claim; an association or prediction claim has none.",
        "report.grade:identification_reason",
    ),
    Rule("Do not argue with a verdict: report it.", "content"),
    Rule(
        "nothing you write changes a run status, a verdict or an assessment.",
        "report.assessment:assess",
    ),
    Rule(
        "the streak rule below does not end the exploration before every hypothesis has a scan.",
        "exploration:stop_reason",
    ),
    Rule(
        "Modifiers are categorical columns that are not the exposure, the outcome or a "
        "population filter of the program, and that the dictionary does not place after the "
        "exposure; only linear families are scanned.",
        "data.subgroups:_refusal",
    ),
    Rule(
        "Code also rates each confirmed candidate's credibility with an adaptation of the "
        "ICEMAN form; the rating changes no verdict and no tier.",
        "report.iceman:rate",
    ),
    Rule("A scan takes at most explore_max_modifiers modifiers.", "tools.exploration:_explore"),
    Rule(
        "the settings cap the procedures and end the exploration after a streak of procedures "
        "under their bar.",
        "exploration:stop_reason",
    ),
    Rule("Propose every surprising ledger entry as a candidate", "items:check_exploration"),
    Rule(
        "your sentence may hold no number that is not in the entry",
        "tools.exploration:_propose",
    ),
    Rule(
        "Only once the run has as many candidates as the settings allow, set a further surprise "
        "aside with a reason, under the same number rule",
        "tools.exploration:_set_aside",
    ),
    Rule(
        "code tests each candidate on the reserve rows, then on the validation source, and sets "
        "its tier.",
        "tools.exploration:_confirm",
    ),
    Rule(
        "The adjusted p of a candidate is its one-sided p times explore_max_candidates",
        "tools.exploration:_confirm",
    ),
    Rule("It changes the covariates or the population.", "tools.analysis:_post_hoc"),
    Rule("a redesign past the cap is refused.", "tools.redesign:_redesign"),
    Rule("on the reserve rows only, after the unseal", "tools.redesign:_redesign"),
    Rule(
        "Its adjusted p is its one-sided p times the tests the reserve rows may see",
        "redesign:try_variant",
    ),
    Rule(
        "Its reason may hold no number except in a plan identifier such as H1.",
        "tools.common:number_refusal",
    ),
    Rule(
        "dominance, after the unseal, names between 2 and 8 blocks of columns",
        "tools.dominance:_dominance",
    ),
    Rule(
        "The sentence holds no number and no word that states a cause",
        "tools.dominance:_propose",
    ),
    Rule(
        "cannot be told apart",
        "report.dominance:wording_problem",
    ),
    Rule(
        "Its text may hold no number except in a plan identifier such as H1: numbers come from "
        "code.",
        "tools.analysis:_deviate",
    ),
    Rule(
        "The reference of an explanation names a record of its own hypothesis",
        "tools.interpret:answer_problems",
    ),
    Rule(
        "no explanation holds a number outside a mark of a fact",
        "tools.interpret:answer_problems",
    ),
    Rule("Record every departure from the plan with deviate", "content"),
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

# Levels. Willroth and Atherton word their asks with "should": their own level, "should".
# Klein and Roodman, Roodman, Lakens and ICEMAN give no shall, must or should for what a step
# does. For those a requirement is "must" when breaking it can change a conclusion and "should"
# otherwise; both levels are assigned by us, not the standard's. Each assigned "must" is marked
# "(level assigned)" in the comment above it.
#
# Fit. Every standard was written for another field. Klein and Roodman and Roodman describe blind
# analysis in nuclear and particle physics: "adapted" here means that the hidden answer is the
# confirmatory result and the unblinding is the unseal. Lakens wrote for psychology t tests,
# correlations and meta-analyses. ICEMAN is an instrument for effect modification in randomised
# trials and meta-analyses; here it is read as a guide for the subgroup scan on an observational
# table, so its prelim about randomisation becomes "before the exposure". Willroth and Atherton
# wrote a deviations table for preregistered studies in psychology.
#
# Sources not reached. MacCoun and Perlmutter 2015 (Nature, blocked): no requirement of that
# article is claimed; the rehearsal on a twin is only named as the analogue of a stand-in data
# stage. Schuirmann 1987 (paywalled): its rule is taken from Lakens 2017, which states it. Holm
# 1979 (paywalled): the step-down rule is the one logos_analysis.multiplicity implements.
# Schandelmaier 2020 (the paper; full text not reached): the ICEMAN form version 1.1 was read in
# full and the card follows the form.
#
# Survey. Lumley wrote for R's survey package: a subset is analysed on the whole design, with a
# zero score outside it, never on the rows left as a new survey. "Adapted" here: the part, the
# population filters and the complete cases are the subset, and logos_analysis.frame.build_analysis
# builds the design (survey.DomainDesign) from every row of the table. Both levels are assigned by
# us, as the vignette gives no shall, must or should.
#
# Present state. When a table repeats a unit, the split keeps each unit in one part, the scan
# clusters its standard errors by unit and it permutes whole units of the same size; the linear and
# logistic regression families of every program cluster theirs too (Cameron and Miller 2015). A
# snapshot written before the split by unit records as a gap how many units cross the parts.

_BLIND = "Blind analysis (Klein and Roodman 2005; Roodman 2003), adapted from particle physics"
_BLIND_SOURCE = "doi:10.1146/annurev.nucl.55.090704.151521; arXiv:physics/0312102"
_HOLM = "Sequentially rejective multiple test (Holm 1979)"
_TOST = "Equivalence by two one-sided tests (Lakens 2017; Schuirmann 1987), adapted from psychology"
_ICEMAN = "ICEMAN v1.1 (Schandelmaier 2020), adapted from randomised trials"
_EWAS = "Environment-wide association study (Patel, Bhattacharya and Butte 2010), adapted"
_SURVEY = "Analysing subsets of a survey (Lumley, survey package vignette), adapted"
_SURVEY_SOURCE = "https://cran.r-project.org/web/packages/survey/vignettes/domain.pdf"
_TARMOS = "TARMOS (Lee 2021) and Sterne et al. 2009, adapted"
_TARMOS_SOURCE = "https://arxiv.org/abs/2004.14066; doi:10.1136/bmj.b2393"
_DEVIATIONS = "Preregistration deviations table (Willroth and Atherton 2024), adapted"
_STROBE = "STROBE statement, item 19 on limitations (von Elm et al. 2007), adapted"
_STROBE_SOURCE = "doi:10.1371/journal.pmed.0040296"
_TEACH_BACK = "Teach-back (Schillinger et al. 2003), adapted from patient communication"
_TEACH_BACK_SOURCE = "doi:10.1001/archinte.163.1.83"
_OVB = "Making sense of sensitivity (Cinelli and Hazlett 2020), robustness value and bounds"
_OVB_SOURCE = "doi:10.1111/rssb.12348"
_IDENTIFICATION_PROOF = "stages/execution/tests/report/test_report_identification.py::"

METHOD_CARDS = (
    MethodCard(
        "lock",
        _BLIND,
        _BLIND_SOURCE,
        (
            # (level assigned) The answer stays hidden until the analysis is complete; a program
            # that ran on a changed plan would not be that analysis.
            Requirement(
                "No program is computed or posted while the lock check finds a difference "
                "between the plan in hand and the plan that was locked.",
                "must",
                "check",
                "prelude:_clean",
            ),
            # (level assigned) The lock check is what the line above relies on.
            Requirement(
                "The lock check compares the plan, the programs, the golden outputs, the "
                "snapshot, the data file and the split with the lock.",
                "must",
                "check",
                "data.lockcheck:problems",
            ),
            # Klein and Roodman: an experiment ideally considers such situations in advance.
            Requirement(
                "What to do when the analysis breaks down is fixed in advance: a change to the "
                "fallbacks or to the table that turns a result into a verdict after the lock is "
                "found.",
                "should",
                "check",
                "data.lockcheck:problems",
            ),
        ),
        roadmap="estimation",
        consumers=(
            "logos_execution.prelude:prelude_rehearsal",
            "logos_execution.prelude:_problems",
        ),
    ),
    MethodCard(
        "rehearsal",
        _BLIND,
        _BLIND_SOURCE,
        (
            # Klein and Roodman simulate the signal and fix the selections before the hidden box
            # is opened. The twin built from released aggregates is the analogue, not the same.
            Requirement(
                "No program runs on the real rows before the plan has been run on the twin and "
                "has given its planned answer and its golden output.",
                "should",
                "check",
                "prelude:_clean",
            ),
        ),
        roadmap="estimation",
        consumers=("logos_execution.prelude:clean_rehearsal", "logos_execution.prelude:_problems"),
    ),
    MethodCard(
        "dry_run",
        _BLIND,
        _BLIND_SOURCE,
        (
            # (level assigned) A dry run on the confirmation rows is read before the unseal.
            Requirement(
                "The report of a dry run holds no estimate, interval or p value of the program.",
                "must",
                "check",
                "data.dryrun:dry_run",
            ),
            # Roodman asks whether any distribution gives away the blinded result.
            Requirement(
                "Nothing shown before the unseal gives away the result.",
                "must",
                "check",
                "blind:require_blind",
            ),
        ),
        roadmap="estimation",
        consumers=("logos_execution.branches:follow", "logos_execution.handoff:build_bundle"),
    ),
    MethodCard(
        "confirmatory",
        _BLIND,
        _BLIND_SOURCE,
        (
            # (level assigned) This is the hidden answer itself.
            Requirement(
                "The result of a confirmatory program goes to a store the analyst cannot read, "
                "and only a receipt (hash and time) stays in the workspace until the unseal.",
                "must",
                "check",
                "programs:post",
            ),
        ),
        roadmap="estimation",
        consumers=("logos_execution.programs:receipts", "logos_execution.judging:store_results"),
    ),
    MethodCard(
        "robustness",
        _BLIND,
        _BLIND_SOURCE,
        (
            # The robustness programs are an extension of the blind phase made by us.
            Requirement(
                "The results are not opened while a fork or a negative control has no receipt.",
                "should",
                "check",
                "tools.unseal:unseal_refusal",
            ),
        ),
        roadmap="sensitivity_analysis",
        consumers=("logos_execution.programs:receipts", "logos_execution.tools.unseal:_unseal"),
    ),
    MethodCard(
        "robustness",
        _TARMOS,
        _TARMOS_SOURCE,
        (
            # Sterne et al. 2009 (BMJ), Box 2, asks for the differences between complete and
            # incomplete cases to be reported; the level is assigned.
            Requirement(
                "The rows with a missing value are compared with the complete rows on the exposure "
                "and on each covariate, as counts, shares and gaps, never as row values.",
                "should",
                "check",
                "data.missingness:complete_vs_incomplete",
            ),
            # Sterne et al.: report the complete-case result beside the imputed one and say that
            # the imputation assumes missing at random.
            Requirement(
                "When the share of incomplete rows on a program's variables is above the setting, "
                "the complete-case result stays the program's result and a sensitivity analysis "
                "stands beside it: multiple imputation under missing at random of a linear "
                "regression program, pooled with Rubin's rules.",
                "should",
                "check",
                "data.missingness:sensitivity_result",
            ),
            # TARMOS asks for a sensitivity analysis on departures from missing at random; the
            # delta adjustment is the one it describes for a continuous outcome.
            Requirement(
                "The imputed outcome values are shifted by a grid of multiples of the outcome's "
                "standard deviation, and the smallest shift at which the estimate crosses the "
                "smallest effect of interest is stated; the covariates keep their imputation "
                "under missing at random.",
                "should",
                "check",
                "data.missingness:sensitivity_result",
            ),
            Requirement(
                "A program whose family or design the imputation cannot serve records a gap in "
                "words, and the run goes on: the families other than linear regression, a survey "
                "design, a categorical variable with missing values and a failed imputation.",
                "should",
                "check",
                "data.missingness:sensitivity_result",
            ),
            # Our own rule: a weakness that code finds bears on the claim.
            Requirement(
                "A tipping point inside the grid, or a failed imputation, is a recorded limitation "
                "that bears on the claim.",
                "should",
                "check",
                "report.grade:grade",
            ),
        ),
        roadmap="sensitivity_analysis",
        consumers=(
            "logos_execution.report.render:_robustness_lines",
            "logos_execution.report.grade:grade",
        ),
    ),
    MethodCard(
        "unseal",
        _BLIND,
        _BLIND_SOURCE,
        (
            # The article says a collaboration can require this; it gives no level word, so the
            # level is assigned. "not by the data analysts alone"
            Requirement(
                "The decision to open the result is taken with a wider group and not by the "
                "analysts alone.",
                "should",
                "different",
                "The researcher decides, at every preset, through a floor on the tool: nobody "
                "else is asked. A researcher who is away leaves the gap ready_to_unseal. The "
                "action catalogue still lists the unseal group as auto.",
            ),
            # (level assigned) Opening early is the failure that blinding exists to prevent.
            Requirement(
                "The result is opened only after the lock holds and the confirmatory analysis "
                "is computed.",
                "must",
                "check",
                "tools.unseal:unseal_refusal",
            ),
            # Klein and Roodman: nothing ensures the result is correct, and a result known to be
            # wrong has no reason to be published.
            Requirement(
                "After the unseal, a result found wrong can be corrected, and the correction is "
                "published beside the original with its status.",
                "should",
                "missing",
                "A posted result is final. The agent can record a deviation and run a post hoc "
                "variant, but no corrected result stands beside the original.",
            ),
        ),
        roadmap="estimation",
        consumers=(
            "logos_execution.workspace:sealed",
            "logos_execution.tools.interpret:check_interpretation",
        ),
    ),
    MethodCard(
        "verdicts",
        _HOLM,
        "https://www.jstor.org/stable/4615733",
        (
            # (level assigned) Holm: the step-down procedure controls the familywise error in the
            # strong sense, whatever the order of the hypotheses. That every hypothesis of the
            # family, the primary included, is adjusted is our choice.
            Requirement(
                "The p values of all hypotheses of the family, the primary included, are adjusted "
                "by Holm, so no verdict depends on the order of the family, and a hypothesis "
                "without a p value stays in the family with p = 1.",
                "must",
                "check",
                "report.judge:judge",
            ),
            # (level assigned) Two Holm families, one per kind of test, each held at alpha, let a
            # plan that mixes both kinds of claim make a false claim with chance near twice alpha.
            # One step-down over every test, with the nulls of one hypothesis as cells of a
            # partition of its parameter (Finner and Strassburger 2002; Goeman, Solari and
            # Stijnen 2010), divides by the hypotheses that can still hold a true null (Shaffer
            # 1986, doi:10.1080/01621459.1986.10478341), which is closed testing with Bonferroni
            # tests and holds the familywise error at alpha.
            Requirement(
                "A verdict that rests on a margin, not on a p value, is adjusted in the same "
                "family: the two one-sided tests that the effect lies inside the margin and the "
                "test that it lies at or beyond it, for each hypothesis whose table reads them and "
                "whose result has a standard error, join the tests against no effect in one "
                "step-down that divides the level by the number of hypotheses still holding a test "
                "not yet rejected. Without a standard error, the interval of level 1 - 2 alpha "
                "decides, the same test unadjusted.",
                "must",
                "check",
                "report.judge:judge",
            ),
        ),
        roadmap="interpretation",
        consumers=(
            "wire:execution.bundle/v1.verdicts",
            "wire:execution.bundle/v1.findings",
        ),
    ),
    MethodCard(
        "verdicts",
        _TOST,
        "doi:10.1177/1948550617697177",
        (
            # (level assigned) Lakens: to conclude equivalence, the 90% interval at alpha 0.05
            # must lie inside the bounds. That is the same test as the two one-sided tests at
            # alpha; the fact below reads the family-adjusted p value of those tests, and the
            # interval only when the result has no standard error.
            Requirement(
                "The fact that an equivalent verdict reads is whether the adjusted p value of the "
                "two one-sided tests is below alpha; without a standard error, whether the "
                "interval of level 1 - 2 alpha (the 90% interval at alpha 0.05) lies inside the "
                "margin.",
                "must",
                "check",
                "report.judge:facts",
            ),
            # (level assigned)
            Requirement(
                "A hypothesis of no effect is supported by the two one-sided tests at alpha.",
                "must",
                "check",
                "report.judge:facts",
            ),
            # Lakens: bounds are prespecified in randomised trials and this "should also be
            # considered best practice".
            Requirement(
                "The equivalence bounds are fixed before the data are analysed.",
                "should",
                "check",
                "data.lockcheck:problems",
            ),
            Requirement(
                "The bounds are justified, from theory, practice or the smallest effect worth "
                "examining.",
                "should",
                "different",
                "This stage reads the margin of the locked plan and does not look at its source "
                "text; the plan sets the margin with its source before the lock.",
            ),
        ),
        roadmap="interpretation",
        consumers=(
            "wire:execution.bundle/v1.verdicts",
            "wire:execution.bundle/v1.findings",
            "logos_execution.story:build_story",
        ),
    ),
    # Cinelli and Hazlett: a confounder whose partial R2 with the exposure and with the outcome are
    # both below RV_q,alpha cannot bring the estimate to insignificance at alpha; a measured
    # covariate bounds a confounder as strong as it (kd = ky = 1). The numbers are those of
    # logos_analysis.sensitivity, tested against sensemakr of R. The article gives no level word:
    # both levels are assigned, and the limit on the claim is our own rule.
    MethodCard(
        "verdicts",
        _OVB,
        _OVB_SOURCE,
        (
            # (level assigned) The word bears on the claim of a causal claim.
            Requirement(
                "Each main verdict carries an identification: robust when the robustness value "
                "at the test level (q = 1) is larger than the partial R2 bound, the larger of its "
                "bounds with the exposure and with the outcome, of the strongest measured "
                "covariate (kd = ky = 1); fragile when it is not; not assessed when the "
                "sensitivity block gives no robustness value or no bound.",
                "must",
                "check",
                "report.grade:identification",
                _IDENTIFICATION_PROOF
                + "test_a_large_robustness_value_is_robust_and_costs_no_point",
            ),
            Requirement(
                "The reason of the identification names the benchmark covariate.",
                "should",
                "check",
                "report.grade:identification",
                _IDENTIFICATION_PROOF + "test_a_causal_claim_below_the_benchmark_loses_one_point",
            ),
            Requirement(
                "A causal claim whose identification is fragile has a limit that bears on the "
                "claim, stated once; an association or prediction claim has none.",
                "should",
                "check",
                "report.grade:identification_reason",
                _IDENTIFICATION_PROOF
                + "test_the_same_numbers_on_an_association_claim_cost_no_point",
            ),
            Requirement(
                "Read the strength of a benchmark against the whole contour of the adjusted "
                "estimate, not one cutoff.",
                "should",
                "different",
                "The word reads only the sufficient condition that both bounds lie below the "
                "robustness value. A covariate with one bound above it is called fragile even "
                "when the adjusted interval at its bound stays away from zero; the report prints "
                "that interval beside the word.",
            ),
        ),
        roadmap="sensitivity_analysis",
        consumers=(
            "wire:execution.bundle/v1.grade",
            "logos_execution.report.render:_unmeasured_robustness_lines",
            "report:Summary of findings",
        ),
    ),
    MethodCard(
        "replication",
        _TOST,
        "doi:10.1177/1948550617697177",
        (
            # Lakens: for anyone sceptical of a study that shows equivalence, an independent
            # replication is the only solution.
            Requirement(
                "A claim of equivalence is backed by an independent replication.",
                "should",
                "different",
                "The main program runs on a validation source and is judged by the same locked "
                "table only when the plan names a source (items:check_replication). No rule "
                "asks for one for an equivalence verdict.",
            ),
        ),
        roadmap="interpretation",
        consumers=("logos_execution.handoff:all_results", "logos_execution.judging:derive"),
    ),
    MethodCard(
        "exploration",
        _ICEMAN,
        "doi:10.1503/cmaj.200077; https://www.iceman.help/files/iceman-rct-form.docx",
        (
            # (level assigned) The form says to stop when the modifier was measured after
            # randomisation; here the cut is the exposure.
            Requirement(
                "The candidate modifier is measured before the exposure.",
                "must",
                "check",
                "data.subgroups:_refusal",
            ),
            Requirement(
                "One candidate is one modifier of one hypothesis, with one direction.",
                "should",
                "check",
                "tools.exploration:_propose",
            ),
            # Item 1.
            Requirement(
                "The direction of the modification was hypothesised before the data.",
                "should",
                "different",
                "Every candidate comes from a scan after the unseal, so the rating of this item "
                "is 'definitely no' by construction (report.iceman:rate). The report labels the "
                "finding a candidate and claims no prior hypothesis.",
            ),
            # Item 2.
            Requirement(
                "Prior evidence supports the modification.",
                "should",
                "different",
                "The stage reads no evidence card text: the hand-off to this stage holds only the "
                "dataset snapshot, the plan and the lock. The rating of this item is 'little or "
                "no support or unclear' (report.iceman:rate) and says so.",
            ),
            # Item 3.
            Requirement(
                "A test of the interaction is made for each candidate on the rows it is given, "
                "one-sided in the direction the scan saw.",
                "should",
                "check",
                "data.candidates:confirm",
            ),
            Requirement(
                "The interaction p value is read in the form's bands (above 0.05, to 0.01, to "
                "0.005, below 0.005).",
                "should",
                "check",
                "report.iceman:rate",
            ),
            # (level assigned) Without a valid test, the tier can state a wrong conclusion.
            Requirement(
                "The rows that test a candidate are other rows than those that chose it, and a "
                "split by unit keeps all rows of a unit in one part.",
                "must",
                "check",
                "data.tables:part_labels",
            ),
            # Item 4.
            Requirement(
                "The p value of a candidate is adjusted for the most candidates a run may have.",
                "should",
                "check",
                "data.candidates:confirm",
            ),
            Requirement(
                "Each scan of a table without a survey design is read against a noise bar: the "
                "95th percentile, over permutations of the outcome, of the largest interaction z "
                "of the scan. Earlier scans of the project on the same rows share that level, so "
                "a later scan reads a higher percentile.",
                "should",
                "check",
                "data.subgroups:subgroup_scan",
            ),
            # Item 5.
            Requirement(
                "A continuous modifier is not cut at a point chosen from the data.",
                "should",
                "check",
                "data.subgroups:_refusal",
            ),
            # Item 7.
            Requirement(
                "Each candidate gets an overall credibility rating from the items, driven by "
                "those that lower it.",
                "should",
                "check",
                "report.iceman:rate",
            ),
        ),
        roadmap="interpretation",
        consumers=(
            "logos_execution.report.render:_iceman_lines",
            "logos_execution.handoff:cards_of",
        ),
    ),
    MethodCard(
        "exploration",
        _BLIND,
        _BLIND_SOURCE,
        (
            # (level assigned) A post hoc result taken for a planned one changes a conclusion.
            Requirement(
                "An analysis made after the unseal is labelled as made after, and is never a "
                "verdict.",
                "must",
                "check",
                "tools.analysis:_post_hoc",
            ),
        ),
        roadmap="interpretation",
        consumers=("wire:execution.bundle/v1.tried_ledger", "logos_execution.handoff:build_bundle"),
    ),
    MethodCard(
        "exploration",
        _EWAS,
        "doi:10.1371/journal.pone.0010746",
        (
            # (level assigned) A pair that is not tested with the same adjustment as the others
            # cannot be compared with them, so the false discovery rate would mean nothing.
            Requirement(
                "Every exposure is tested against each outcome with the same adjustment.",
                "must",
                "check",
                "data.screen:adjustment",
            ),
            # (level assigned) Without control of the false discovery rate, a screen of many
            # columns lists chance findings.
            Requirement(
                "The false discovery rate over all tests of the screen is controlled.",
                "must",
                "check",
                "data.screen:screen",
            ),
            Requirement(
                "A finding is validated on data the screen did not use.",
                "must",
                "check",
                "screening:confirm_cards",
            ),
            Requirement(
                "The screen runs the same way on the same table, whoever asks.",
                "should",
                "check",
                "screening:screen_exposures",
            ),
        ),
        roadmap="estimation",
        consumers=(
            "logos_execution.screening:summary",
            "logos_execution.report.render:_screen_lines",
        ),
    ),
    MethodCard(
        "confirmatory",
        _SURVEY,
        _SURVEY_SOURCE,
        (
            # (level assigned) Standard errors of a subset taken as a new survey are wrong, which
            # can turn a result into a different verdict. The frame is built by
            # logos_analysis.frame:build_analysis; this module reaches it through prepare.
            Requirement(
                "A program on a part, a population or the complete cases of a survey is estimated "
                "on the whole design: the rows outside the subset keep their cluster and stratum "
                "and score zero, so the variance keeps the clusters and strata of the design.",
                "must",
                "check",
                "data.subgroups:prepare",
            ),
        ),
        roadmap="estimation",
        consumers=(
            "wire:execution.bundle/v1.confirmatory_results",
            "logos_execution.programs:receipts",
        ),
    ),
    MethodCard(
        "exploration",
        _SURVEY,
        _SURVEY_SOURCE,
        (
            # (level assigned) The scan and the reserve test decide which candidates earn a tier.
            Requirement(
                "The subgroup scan and the reserve test estimate each cell with the survey design "
                "of the data card.",
                "must",
                "check",
                "data.subgroups:interaction_scan",
            ),
            Requirement(
                "A noise bar of a scan under a survey design permutes within strata and between "
                "clusters.",
                "should",
                "different",
                "No such bar is built: a permutation of the outcome that keeps the weights, the "
                "clusters and the strata fixed is not the sampling distribution of a design. A "
                "scan under a design has no noise bar, is no surprise, and its entry says why "
                "(data.subgroups.NO_BAR_UNDER_DESIGN); no candidate gains a tier from it.",
            ),
        ),
        roadmap="estimation",
        consumers=("logos_execution.exploration:stop_reason", "logos_execution.handoff:seeds_of"),
    ),
    MethodCard(
        "packaging",
        _DEVIATIONS,
        "doi:10.1177/25152459231213802",
        (
            # Willroth and Atherton: researchers "should" disclose all deviations; each one in
            # a separate row.
            Requirement(
                "Each deviation is its own entry of the deviation log.",
                "should",
                "check",
                "report.bundle:_describe_deviation",
            ),
            Requirement(
                "Each deviation states its reason.",
                "should",
                "check",
                "tools.analysis:_deviate",
            ),
            Requirement(
                "Each deviation states when it was made.",
                "should",
                "check",
                "programs:deviate",
            ),
            Requirement(
                "Each deviation has a type from a fixed list.",
                "should",
                "different",
                "Code types the two deviations it records (result not used, technical rerun). "
                "A deviation of the agent has the type reported.",
            ),
            Requirement(
                "The locked wording of the plan part is attached to a deviation that names a plan "
                "id.",
                "should",
                "check",
                "report.bundle:_describe_deviation",
            ),
            Requirement(
                "Each deviation names the plan part it departs from.",
                "should",
                "missing",
                "No rule asks the agent to name a plan id. An entry that names none says that no "
                "locked wording is attached.",
            ),
            Requirement(
                "Each deviation carries an impact statement: what it changed and the verdict and "
                "grade of each hypothesis it names.",
                "should",
                "check",
                "report.bundle:_describe_deviation",
            ),
            Requirement(
                "The result of the preregistered analysis is reported beside the deviated one.",
                "should",
                "different",
                "The confirmatory result stays in the bundle and a post hoc result is listed "
                "beside it. A deviation entry does not link the two results.",
            ),
            Requirement(
                "The steps the plan left open, where the researcher had to decide, are reported.",
                "should",
                "different",
                "The bundle lists every post hoc analysis and the tried ledger. A decision the "
                "plan left open is listed only if the agent records it as a deviation.",
            ),
            Requirement(
                "Deviations are documented throughout the work, and the plan is reviewed against "
                "what ran at the end.",
                "should",
                "missing",
                "A rerun and an unused result are logged as they happen. No closing step compares "
                "the lock with what ran.",
            ),
        ),
        roadmap="interpretation",
        consumers=(
            "logos_execution.handoff:build_bundle",
            "logos_execution.report.render:results_md",
        ),
    ),
    MethodCard(
        "replicator",
        _BLIND,
        _BLIND_SOURCE,
        (
            # Klein and Roodman: blinding does not ensure the result is correct, and there is no
            # reason to publish a result known to be wrong.
            Requirement(
                "A result that fails a check after the unseal is not published as it stands.",
                "should",
                "different",
                "Every program is run again and its result compared with the envelope "
                "(items:check_replicator). A difference makes the item red and the run ends with "
                "a gap; the result still travels with that gap.",
            ),
        ),
        roadmap="estimation",
        consumers=(
            "logos_execution.handoff:build_bundle",
            "logos_execution.report.render:_replicator_lines",
        ),
    ),
    # STROBE item 19 says "Discuss": it gives no must or should, so both levels are assigned by us.
    # It asks for limitations of the study, taking into account the sources of potential bias or
    # imprecision, and for the direction and magnitude of any potential bias. "Adapted" here: one
    # model call lists the explanations of each main result and code checks what it cites; the
    # researcher's own reasons from the lock are set against the results.
    MethodCard(
        "interpretation",
        _STROBE,
        _STROBE_SOURCE,
        (
            Requirement(
                "Name, for each main result, the sources of bias or imprecision that could "
                "explain it, each with the test that tells it from the others, and cite only "
                "records of the run.",
                "should",
                "check",
                "tools.interpret:answer_problems",
            ),
            Requirement(
                "State the direction and the size of a potential bias.",
                "should",
                "different",
                "The explanations name no size. The package states the size of unmeasured "
                "confounding as an E-value, computed by code in a separate field; a model never "
                "types a number.",
            ),
        ),
        roadmap="interpretation",
        consumers=("logos_execution.report.result_package:build_package",),
    ),
    # Schillinger et al. describe teach-back as a check that the person understood, by asking them
    # to say it back in their own words; they give no shall, must or should for a research claim,
    # so the levels are assigned by us. "Adapted" here: the researcher says back what the result
    # shows and what it does not, and the sentence is the condition of the final claim.
    MethodCard(
        "claim_acceptance",
        _TEACH_BACK,
        _TEACH_BACK_SOURCE,
        (
            # (level assigned) A final claim that no researcher owns is a claim of the machine.
            Requirement(
                "A final claim is accepted by the researcher, with one sentence of their own "
                "words; no agent accepts it or writes the sentence.",
                "must",
                "check",
                "tools.acceptance:_accept",
            ),
            Requirement(
                "The sentence is read for whether the researcher understood the result.",
                "should",
                "different",
                "Code stores the sentence and who wrote it and does not read it. The agent and "
                "the researcher read the result together after the unseal, and the sentence "
                "stays as the researcher wrote it.",
            ),
        ),
        roadmap="interpretation",
        consumers=("logos_execution.report.result_package:build_package",),
    ),
)


# The boundary map: where a model's output enters the evidence bundle, and what controls it. A
# field may have several rows. A row says what the code does today, including what it leaves open.
# The agent computes nothing: every number, verdict, grade and next step is set by code.
BOUNDARIES = (
    Boundary("id", "derive", "report.bundle:build_bundle"),
    Boundary("version", "derive", "report.bundle:build_bundle"),
    Boundary("pinned", "derive", "report.bundle:build_bundle"),
    # A released result is used only when its hash is the receipt of the post.
    Boundary("confirmatory_results", "derive", "judging:store_results"),
    Boundary("verdicts", "derive", "report.judge:judge"),
    Boundary("verdicts", "check", "items:check_verdicts"),
    # The statement is the locked wording of the plan's interpretation table with its numbers
    # filled in by code. The Skeptic checks that it is no stronger than the verdict and grade.
    Boundary("verdicts.statement", "derive", "report.judge:_verdict"),
    Boundary("verdicts.statement", "judge", "the Skeptic: interpretation"),
    Boundary("grade", "derive", "report.grade:grade"),
    Boundary("diagnostics", "derive", "report.bundle:build_bundle"),
    Boundary("robustness", "derive", "report.bundle:_robustness"),
    # A post hoc variant is run by code and labelled post hoc; it is never a verdict. The agent
    # chooses the covariates or the population, and the reason is only checked for numbers.
    Boundary("robustness.change", "bound", "tools.analysis:_post_hoc"),
    Boundary("robustness.reason", "check", "tools.common:number_refusal"),
    Boundary("robustness", "judge", "the Skeptic: robustness"),
    # The type, the locked wording and the impact are written by code. The words of what and why
    # are the agent's: they may hold no number except a plan identifier, the researcher approves
    # the call, and nothing tests that every departure is recorded; the Skeptic looks for one
    # that is passed over.
    Boundary("deviation_log", "derive", "report.bundle:_describe_deviation"),
    Boundary("deviation_log.what", "check", "tools.common:number_refusal"),
    Boundary("deviation_log.why", "check", "tools.common:number_refusal"),
    Boundary("deviation_log", "judge", "the Skeptic: deviation"),
    # Code runs the scan and draws the noise bar. The agent picks the hypothesis and the
    # modifiers, within the settings limits, and a scan is not repeated.
    Boundary("tried_ledger", "derive", "data.subgroups:subgroup_scan"),
    Boundary("tried_ledger.arguments", "bound", "tools.exploration:_explore"),
    # Why an entry is set aside is the agent's words; its numbers must be in the entry.
    Boundary("tried_ledger.set_aside", "check", "tools.exploration:_set_aside"),
    # Only an entry above its noise bar that no candidate or reason covers can be proposed, up
    # to the settings limit. Code picks the cell, the level and the direction.
    Boundary("candidates", "check", "tools.exploration:_entry"),
    Boundary("candidates.claim_key", "derive", "handoff:_lane"),
    # Code sets the tier from the test on the reserve rows and the validation source.
    Boundary("candidates.confirmation_tier", "derive", "tools.exploration:_confirm"),
    Boundary("candidates.details", "derive", "handoff:_lane"),
    # The statement is one sentence of the agent. Its numbers must be numbers of the ledger
    # entry; no code tests that its words fit the tier. The Skeptic looks for a candidate
    # described as confirmed without the tier.
    Boundary("candidates.details.card.statement", "check", "tools.exploration:_propose"),
    # A screen candidate is made by code from the screen; its statement is code text.
    Boundary("candidates.details.card.screen", "derive", "screening:screen_exposures"),
    Boundary("diagnostics.exposure_screen", "derive", "data.screen:screen"),
    Boundary("candidates.details.card.statement", "judge", "the Skeptic: overclaim"),
    Boundary("tables_and_figures", "derive", "report.figures:figure_data"),
    Boundary("tables_and_figures.table_one", "derive", "table_one:describe_exposure_groups"),
    Boundary("tables_and_figures.exposure_shape", "derive", "shape:describe_shape"),
    Boundary(
        "tables_and_figures.specifications", "derive", "report.specifications:specification_entries"
    ),
    Boundary(
        "tables_and_figures.method_references", "derive", "report.references:reference_entries"
    ),
    Boundary("confirmatory_results.practical_scale", "derive", "data.results:_practical_scale_of"),
    Boundary("replication_package", "derive", "report.package:replication_package"),
    Boundary("replicator_report", "derive", "report.package:replicator_report"),
    Boundary("replicator_report", "check", "items:check_replicator"),
    Boundary("verdicts.claim_ceiling", "derive", "report.claims:ceiling_of"),
    # The run status of a program reads its result and the deviation log; the assessment of a
    # claim reads the status, the verdict, the timing condition, the flags and the freshness label.
    Boundary("verdicts.execution_status", "derive", "report.assessment:execution_status"),
    Boundary("verdicts.assessment", "derive", "report.assessment:assess"),
    Boundary("robustness.data_doubt_fork", "derive", "data.doubts:fork_body"),
    Boundary("envelope_log", "derive", "workspace:log_event"),
    Boundary("next_step", "derive", "report.bundle:_next_step"),
    Boundary("ended_blind", "derive", "prelude:prelude_blind_end"),
    # The sentence is the researcher's: code stores the words the researcher typed with their
    # approval and refuses an approval no researcher gave.
    Boundary("claim_acceptances", "check", "tools.acceptance:_accept"),
)
