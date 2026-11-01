"""Hard rules stated in the engine prompt, each with the code that enforces it.

``tests/unit/test_prompt_rules.py`` asserts every phrase is in the prompt and every ``check``
resolves. ``check`` is ``module:function`` under ``logos_execution``. A rule marked ``content`` is
a judgment of the model that code cannot verify; the prompt gives it as guidance.
"""

from typing import NamedTuple


class Rule(NamedTuple):
    phrase: str
    check: str


ENGINE = (
    Rule("A scan already in the ledger is refused.", "tools.exploration:_same_scan"),
    Rule(
        "an entry of the envelope with an error is repaired with rerun_program; a posted result "
        "is final.",
        "tools.unseal:_rerun",
    ),
    Rule(
        "request_unseal opens the results once the lock, the rehearsal and every posted program "
        "are in order.",
        "tools.unseal:unseal_refusal",
    ),
    Rule("A flag never changes a verdict; it lowers the grade.", "report.grade:grade"),
    Rule("Do not argue with a verdict: report it.", "content"),
    Rule(
        "the streak rule below does not end the exploration before every hypothesis has a scan.",
        "exploration:stop_reason",
    ),
    Rule(
        "Modifiers are categorical columns that are not the exposure, the outcome or a "
        "population filter of the program; only linear families are scanned.",
        "data.subgroups:_refusal",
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
    Rule(
        "Its reason may hold no number except in a plan identifier such as H1.",
        "tools.common:number_refusal",
    ),
    Rule(
        "Its text may hold no number except in a plan identifier such as H1: numbers come from "
        "code.",
        "tools.analysis:_deviate",
    ),
    Rule("Record every departure from the plan with deviate", "content"),
)


class Requirement(NamedTuple):
    text: str  # what the standard asks, in our words
    level: str  # "must" | "should"
    status: str  # "check" | "guidance" | "different" | "missing"
    detail: str  # "module:function" for check; the reason for different or missing; "" for guidance


class MethodCard(NamedTuple):
    step: str  # the contract item
    standard: str
    source: str  # DOI or URL
    requirements: tuple[Requirement, ...]


LEVELS = ("must", "should")
STATUSES = ("check", "guidance", "different", "missing")

# Levels. Dmitrienko and Tamhane word the gate with "must": that is their own level and it is
# "must" here. Willroth and Atherton word their asks with "should": their own level, "should".
# Klein and Roodman, Roodman, Lakens and ICEMAN give no shall, must or should for what a step
# does. For those a requirement is "must" when breaking it can change a conclusion and "should"
# otherwise; both levels are assigned by us, not the standard's. Each assigned "must" is marked
# "(level assigned)" in the comment above it.
#
# Fit. Every standard was written for another field. Klein and Roodman and Roodman describe blind
# analysis in nuclear and particle physics: "adapted" here means that the hidden answer is the
# confirmatory result and the unblinding is the unseal. Dmitrienko and Tamhane wrote for
# clinical trials with ordered endpoints. Lakens wrote for psychology t tests, correlations and
# meta-analyses. ICEMAN is an instrument for effect modification in randomised trials and
# meta-analyses; here it is read as a guide for the subgroup scan on an observational table, so
# its prelim about randomisation becomes "before the exposure". Willroth and Atherton wrote a
# deviations table for preregistered studies in psychology.
#
# Sources not reached. MacCoun and Perlmutter 2015 (Nature, blocked): no requirement of that
# article is claimed; the rehearsal on a twin is only named as the analogue of a stand-in data
# stage. Schuirmann 1987 and Holm 1979 (paywalled): their rules are taken from Lakens 2017 and
# Dmitrienko and Tamhane 2007, which state them. Schandelmaier 2020 (the paper; full text not
# reached): the ICEMAN form version 1.1 was read in full and the card follows the form.
#
# Present state. The split into exploration, reserve and confirmation rows is made per row, so
# the rows of one unit can sit in two parts. The scan clusters its standard errors by unit and
# permutes whole units of the same size.

_BLIND = "Blind analysis (Klein and Roodman 2005; Roodman 2003), adapted from particle physics"
_BLIND_SOURCE = "doi:10.1146/annurev.nucl.55.090704.151521; arXiv:physics/0312102"
_GATE = "Serial gatekeeping and Holm (Dmitrienko and Tamhane 2007), adapted from clinical trials"
_TOST = "Equivalence by two one-sided tests (Lakens 2017; Schuirmann 1987), adapted from psychology"
_ICEMAN = "ICEMAN v1.1 (Schandelmaier 2020), adapted from randomised trials"
_DEVIATIONS = "Preregistration deviations table (Willroth and Atherton 2024), adapted"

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
                "should",
                "different",
                "The dry run shows, on the confirmation rows, the reading of each diagnostic "
                "(a test statistic of the model's assumptions), the missing share per exposure "
                "arm and the drift of the row count. None is an estimate, but a reading can "
                "hint at one and no rule tests that it cannot.",
            ),
        ),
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
                "missing",
                "The unseal is auto at the three presets of the action catalogue. A tool call "
                "under must_ask would send approved_by user, and the Platform answers 409 "
                "UNSEAL_APPROVAL_UNSUPPORTED.",
            ),
            # (level assigned) Opening early is the failure that blinding exists to prevent.
            Requirement(
                "The result is opened only after the lock, the rehearsal and every posted "
                "program are in order.",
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
    ),
    MethodCard(
        "verdicts",
        _GATE,
        "doi:10.1002/pst.291",
        (
            # Dmitrienko and Tamhane: one must reject all hypotheses in a serial gatekeeper
            # family "to test subsequent families". The word is theirs.
            Requirement(
                "A later hypothesis can pass its adjusted p value only if the primary "
                "hypothesis is supported.",
                "must",
                "check",
                "report.judge:judge",
            ),
            # (level assigned) Their text allows any test that controls the family-wise error
            # for the last family, Holm as the example; the choice of Holm is ours.
            Requirement(
                "The p values of the later hypotheses are adjusted by Holm, and a hypothesis "
                "without a p value stays in the family with p = 1.",
                "must",
                "check",
                "report.judge:judge",
            ),
            # The text of the gate speaks of every hypothesis of a later family.
            Requirement(
                "A verdict that rests on an interval and a margin, not on a p value, is gated "
                "and adjusted like the others.",
                "must",
                "different",
                "An equivalence verdict (the equivalent row, and the supported and contradicted "
                "rows of a hypothesis of no effect) reads an interval and no adjusted p value. "
                "Behind a closed gate a supported or contradicted verdict of that kind is "
                "labelled as outside the family; the equivalent verdict keeps its word with the "
                "note that its p value was not judged. Behind an open gate none is Holm-adjusted.",
            ),
        ),
    ),
    MethodCard(
        "verdicts",
        _TOST,
        "doi:10.1177/1948550617697177",
        (
            # (level assigned) Lakens: to conclude equivalence, the 90% interval at alpha 0.05
            # must lie inside the bounds. The fact below is that reading.
            Requirement(
                "The fact that an equivalent verdict reads is whether the interval of level "
                "1 - 2 alpha (the 90% interval at alpha 0.05) lies inside the margin.",
                "must",
                "check",
                "report.judge:_facts",
            ),
            # (level assigned)
            Requirement(
                "A hypothesis of no effect is supported by the two one-sided tests at alpha.",
                "must",
                "different",
                "Its supported verdict reads the 1 - alpha interval inside the margin. That is "
                "the two one-sided tests at alpha / 2: stricter than the procedure, with the "
                "same bounds.",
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
                "missing",
                "The scan refuses the exposure, the outcome, a filter column and a number. "
                "Nothing refuses a modifier measured after the exposure.",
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
                "Every candidate comes from a scan after the unseal, so the form rates item 1 "
                "'definitely no'. The report labels it a candidate and claims no prior "
                "hypothesis; the rating is not printed.",
            ),
            # Item 2.
            Requirement(
                "Prior evidence supports the modification.",
                "should",
                "missing",
                "The exploration does not read the evidence cards of the hypothesis stage for "
                "the modifier.",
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
                "missing",
                "A candidate gets a tier when its adjusted one-sided p value is below alpha and "
                "its sign agrees. No band rating is computed.",
            ),
            # (level assigned) Without a valid test, the tier can state a wrong conclusion.
            Requirement(
                "The rows that test a candidate are independent of the rows that chose it.",
                "must",
                "different",
                "The reserve rows are other rows than the exploration rows, but the split is "
                "made per row: a unit can have rows in both parts. The test clusters its "
                "standard errors by unit, which does not make the parts independent.",
            ),
            # Item 4.
            Requirement(
                "The p value of a candidate is adjusted for the most candidates a run may have.",
                "should",
                "check",
                "data.candidates:confirm",
            ),
            Requirement(
                "Each scan is read against a noise bar: the 95th percentile, over permutations "
                "of the outcome, of the largest interaction z of the scan.",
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
                "missing",
                "The tier says where the candidate was tested (reserve rows, validation source, "
                "unsealed rows). It is not a credibility rating and the form's capping rule is "
                "not applied.",
            ),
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
    ),
)
