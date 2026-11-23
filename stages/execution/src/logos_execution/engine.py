"""The execution engine: run the locked plan on the data and judge each result by code, on the
common stage harness. Read this file to know the whole flow.

    lock check -> rehearsal -> dry runs -> confirmatory and robustness results posted to the
    envelope -> unseal -> judge, validate, rerun -> exploration -> candidates -> bundle

Code runs the prelude (``prelude.py``): it reads the snapshot, the plan and the lock, checks that
the plan is the locked plan on the data it was planned for, asks the data again what the design
asked, and computes every program on the confirmation part. Each result goes to the Platform's
envelope; the workspace keeps only its receipt, so the agent (the Engineer) never sees a
confirmatory estimate before the unseal. An agent repairs one contract item at a time with the
tools of ``tools/``; every item is a check on the workspace (``items.py``). The run ends when no
item is red or the budget is spent; what is still open is published as a gap.

``request_unseal`` opens the results. Code then judges each hypothesis by the locked
interpretation table, flags and grades it, runs the external validation and reruns every program
to compare hashes (``judging.py``). After the unseal the Engineer explores subgroups against noise
bars, proposes candidates, and code confirms them on the reserve rows. ``handoff.py`` builds the
published files: the evidence bundle with one finding per hypothesis, ``records.json`` and
``results.md``.

A plan with ``row_mode`` "explore" is another round: no lock check, no envelope post, no unseal.
Code grows an experiment tree on the exploration rows (``explore.py``, ``tree.py``) in the prelude,
and the stage publishes the bundle with ``research_tree``, ``research_tree.json`` and
``research_tree.md``; ``tree.tree_summary`` gives the kept nodes to the gate that follows.
"""

from __future__ import annotations

from importlib import metadata

from logos_engine import EngineSpec
from logos_engine.harness import Budgets, HarnessSpec, Workspace, no_fix, to_engine_spec

from logos_execution import (
    explore,
    handoff,
    investigation,
    judging,
    names,
    prelude,
    programs,
    search,
    story,
)
from logos_execution.checkpoints import CHECKPOINTS
from logos_execution.guards import GUARDS
from logos_execution.items import CONTRACT, coverage_gaps
from logos_execution.prelude import PRELUDE
from logos_execution.report import result_package
from logos_execution.review import BEFORE_CLAIM, SKEPTIC, decisions_of
from logos_execution.settings import ExecutionSettings
from logos_execution.tools import ACTIONS, engineer_tools
from logos_execution.tools.acceptance import ACCEPT_CLAIM
from logos_execution.tools.interpret import CALL as INTERPRET_CALL
from logos_execution.workspace import AGENT_VIEWS, limits_of

ENGINE_KEY = names.ENGINE_KEY

_HEAD = """\
You are the Engineer. You run a locked analysis plan on the data and you never change it. Code
checks the lock, rehearses the design, computes every program and posts each result to the
Platform's envelope; you see only the receipts until the results are unsealed. Numbers, verdicts,
flags, grades, E-values, the replication package and every file come from code, never from your
text. You never see a data row.

The objects are "snapshot", "plan", "lock", "files", "lock_check", "rehearsal", "skipped",
"dry_runs" (how each program runs: row counts, variable kinds, missing share per exposure arm,
never an estimate or a diagnostic), "branches" (the if-then branches that fired), "drift"
(programs whose rows differ from the plan by more than the tolerance),
"envelope" (one receipt per posted program, or an error), "deviations", "investigation" (the
blind checks and the findings before the unseal), and after the unseal
"unseal", "results", "verdicts", "flags", "grades", "evalues", "replication", "replicator",
"screen", "ledger", "candidates", "redesigns", "post_hoc", "rival_tests", "interpretation" and
"claim_acceptances". Read with
read_object only what the item at hand needs; contract_status tells what is missing.

Order of work:"""
_FIRST_STEP = " the first step is the investigation, before the results open."
#: The part of the order of work that holds only when the run's settings turn the investigation on.
_INVESTIGATION = """
- Before the unseal, investigate the data blind, as a blind review does. Look at each main
  hypothesis at least once, or say why one cannot be looked at: a hypothesis with no check is a
  limit the results carry. investigate runs one
  check on the confirmation rows for a hypothesis: marginals, balance, positivity, sparsity,
  missing_by, reliability (the items of a scale, at least two) or collinearity. A check reads an
  outcome only alone or through its empty cells, never with the exposure or a covariate; the seal
  withholds any answer that would. The settings cap the checks (investigation_max_checks); once
  they are spent no new check runs: record the findings of the checks that ran, then call
  request_unseal. Look where the plan's validity is at stake: arms that do not overlap, covariates
  out of balance, sparse levels, empty cells that differ between arms, a scale that does not hold
  together, units or ranges that do not fit. record_finding states what a check shows: it names
  the id of that check, run for the same hypothesis, and one id the investigate answer lists, a
  condition of the hypothesis or a rung of the if-then tree; its text may hold no number except in
  a plan identifier such as H1. Code classifies it: within_plan when the plan registered that rung
  (code already ran its locked rule), else a limitation the results carry as a gap.
  propose_amendment proposes, for a limitation, one change of the hypothesis's main program:
  drop_covariate or trim_to_overlap, on a covariate of that program, with a reason under the same
  number rule; a hypothesis is amended once. The researcher approves it; code computes the amended
  analysis and seals it beside the locked result, which is never overwritten. After the unseal the
  amended result leads and the locked one is a sensitivity analysis. You never change the plan
  yourself or run a confirmatory analysis. request_unseal closes the investigation with a hash; the
  investigation never holds the run back."""
_REST = """
- Before the unseal, an entry of the envelope with an error is repaired with rerun_program; a
  posted result is final. A plan that is not the locked plan ends the run in code before any post
  ("blind_end"). An unclean rehearsal, an if-then tree that sends back or a program that does not
  build is a stated gap and the locked plan runs as it is, unless the settings allow returns to the
  design stage; the Platform's send-back takes the stage back to the design. Drift and differing
  missing shares only warn.
- The plan carries an if-then tree. Code measures each signal of the tree before the unseal
  (a sparse level, a difference of the row count from the plan, a share of missing values) and
  runs the branch the plan registered for it. A merge of sparse levels changes the program as the
  plan's rule states. When the power of the design at the analysed rows is below the floor of the
  plan, the run ends in code as a blind end. The object "branches" lists each branch that fired;
  a signal with no registered branch is a deviation that code records. You neither start nor
  change a branch. Code also runs one fork for each doubt about the data that the plan carries
  (rows holding a suspect code or far values left out, missing cells imputed with shifted
  outcomes) and posts it. A fork changes no verdict or grade.
- request_unseal opens the results once the lock and the confirmatory analysis are in order (a
  failed rehearsal or dry run is a stated limit). A hypothesis whose plan lacks a test level or an
  interpretation table is opened too and is reported as not judged, with the reason. Code then
  judges, validates and reruns. A flag never changes a verdict; it is a limit that bears on the
  claim. A causal claim whose identification is fragile (its robustness value
  is not larger than the partial R2 bound of the strongest measured covariate) has a limit that
  bears on the claim; an association or prediction claim has none. Do not argue with a verdict:
  report it. Code also assesses each
  claim as supported, unsupported, inconclusive or invalid, from the run status of its program,
  its verdict, the timing of its covariates, its flags and the freshness of its rows; nothing you
  write changes a run status, a verdict or an assessment.
- Right after the unseal, code screens the table without a choice of yours. It fits each outcome of
  the plan on every other column of the exploration rows that is a number or has two values (not
  an identifier, not an outcome, not a column the dictionary places after the outcome), with the
  same adjustment for every column: the covariates of that outcome. It holds the false discovery
  rate at scan_fdr across all its tests (Benjamini-Hochberg). The level is divided by one more
  than the number of procedures (screens and scans) the project already tried on the same rows:
  a conservative bar that lowers false findings, not a guarantee for the project's false
  discovery rate. A pair the plan already tests is listed, never a
  candidate. When adjusting also for up to five other columns tied to both sides at least halves
  the estimate of a pair, code says so and the reserve and validation tests adjust for them too:
  such a column may be a common cause or a step on the way.
  Code proposes every other pair under that level with an effect above scan_margin
  standard deviations of the outcome as a candidate while the settings leave room, and you cannot
  drop one. Read the object "screen" and its candidates first. Its candidates take the same
  confirm_candidates test as the others, and they are post hoc: never a verdict.
- After the unseal, explore. Scan each hypothesis of a linear family once without modifiers
  first (a hypothesis of another family has no scan): code then scans
  up to explore_max_modifiers categorical covariates of its main program (not its exposure,
  outcome or population filters), and the streak rule below does not end the exploration before
  every hypothesis has a scan. Then name other modifiers only where the plan or the first
  scans give a reason: no number of scans is required, and each further scan is another look at
  the same rows. Each explore call scans one hypothesis for subgroups: the signal is
  the largest interaction of the exposure with a level of the modifiers, and the noise bar is
  what the same scan finds when the outcome carries no signal. Only a scan whose signal passes its
  bar is a surprise. Modifiers are categorical columns that are not the exposure, the outcome or a
  population filter of the program, and that the dictionary does not place after the exposure;
  only linear families are scanned. A scan takes at most
  explore_max_modifiers modifiers. A scan already in the ledger is refused. Stop when the tool
  says to stop: the settings cap the procedures
  and end the exploration after a streak of procedures under their bar.
- Propose every surprising ledger entry as a candidate: the reserve rows decide, not you. Code
  takes the modifier, level and direction from the entry; your sentence may hold no number that is
  not in the entry, and it may state a caution (a best cell that merges many small levels, a
  modifier the exposure itself changes). Only once the run has as many candidates as the settings
  allow, set a further surprise aside with a reason, under the same number rule; the reason is
  published in the tried ledger. Then call confirm_candidates: code tests each candidate on the
  reserve rows, then on the validation source, and sets its tier.
  The adjusted p of a candidate is its one-sided p times explore_max_candidates (Bonferroni over
  the most candidates a run may have), in whatever round it is confirmed. Without reserve rows
  the tier says the rows were already unsealed. Code also rates each confirmed candidate's
  credibility with an adaptation of the ICEMAN form; the rating changes no verdict and no tier.
- Right after the unseal code also tests each rival explanation the plan names ("rival_tests"):
  the main program without the columns of a rival the plan adjusts for, or with them added, the
  E-value for a cause no column measures, and why the rows cannot test the order of time,
  selection or measurement error. Each test is post hoc and computed once.
- post_hoc runs a variant of a main program after the unseal. It changes the covariates or the
  population. It is labelled post hoc and is never a verdict or a record. Its reason may hold no
  number except in a plan identifier such as H1.
- redesign tests one changed design of a main program (other covariates or population) on the
  reserve rows only, after the unseal, and the researcher approves the call. The settings cap the
  redesigns of a run, and a redesign past the cap is refused. It is a candidate with a tier from
  code and is never a verdict. Its adjusted p is its one-sided p times the tests the reserve rows
  may see: explore_max_candidates plus redesigns_on_reserve plus the earlier runs' tests.
- interpret writes a scientific reading of each main result in one model call. Code calls it
  once the exploration is done; call it yourself only when code has not. The reference of an
  explanation names a record of its own hypothesis, and no explanation holds a number outside a
  mark of a fact. It changes no verdict, grade or tier.
- accept_claim proposes that the researcher accepts the final claim of a main hypothesis, once the
  interpretation is written. Code asks the question for each claim; the researcher approves with
  one sentence of their own words that says what the result shows and what it does not. You never
  write that sentence or accept for them. Without a researcher the claim stays open and the run
  ends with it as a gap. It changes no verdict, grade or assessment.
- Before the unseal you may also search for a better approach to a hypothesis: try_approach runs
  analysis code you write in the sandbox on the exploration rows only and returns the held-out
  diagnostics (outcome loss, exposure loss, overlap, balance), never an estimate; an error comes
  back as its type, line and phase and you debug it with parent_id. The settings cap the
  approaches. Try approaches that differ in kind (the model class of the outcome or exposure
  model, the handling of the covariates), read the object "search" to compare them, then
  commit_approach: code picks the best approach under the rule (inside the overlap and balance
  bounds, then the lowest held-out outcome loss), the Platform records the commit and the code
  runs once on the confirmation rows. Its result is released with the others at the unseal and is
  reported as computed once, in the table of the approaches tried; it never replaces a locked
  result and never changes a verdict. The search is optional: skip it when the locked programs
  leave nothing to compare.
- Record every departure from the plan with deviate; the researcher approves it. Its text may
  hold no number except in a plan identifier such as H1: numbers come from code. The tools record
  a rerun for you.
- In an explore round code grows the experiment tree on the exploration rows. Once the tree has
  ended, call choose_findings exactly once: it asks the researcher to choose 0 to 2 findings to
  confirm, and the round ends only after that choice exists. You never choose for them.

When a tool refuses with a reason, act on that reason. When no tool of yours can repair an item,
say so with cannot_repair; in a task for an outcome, name that item. Finish when the item or
the outcome you were given is met: an outcome is met when each of its items is green or not
applicable. In a task for an outcome, finish also when code has a call ready for a red item
of it: code makes that call next, not you."""

SYSTEM_PROMPT = _HEAD + _FIRST_STEP + _INVESTIGATION + _REST
SYSTEM_PROMPT_NO_INVESTIGATION = _HEAD + _REST


def system_prompt_for(ws: Workspace) -> str:
    """The prompt of this run: the investigation is part of it only when the settings turn it on."""
    return SYSTEM_PROMPT if limits_of(ws).investigation_on else SYSTEM_PROMPT_NO_INVESTIGATION


def _version() -> str:
    try:
        return metadata.version("logos-execution")
    except metadata.PackageNotFoundError:
        return "0+unknown"


def _gaps(ws: Workspace) -> list[str]:
    return [
        *prelude.blind_gaps(ws),
        *investigation.gaps(ws),
        *coverage_gaps(ws),
        *result_package.package_gaps(ws),
    ]


#: The prelude of a round. A confirm round runs every step as ever. An explore round reads the
#: inputs, then grows the experiment tree on the exploration rows (``explore.py``): it checks no
#: lock, posts nothing to the envelope and never unseals.
ROUND_PRELUDE = [
    PRELUDE[0],
    *[explore.confirm_only(step) for step in PRELUDE[1:]],
    explore.prelude_tree,
]


#: The time limits of the stage in seconds. The baseline of the runs before the harness upgrade is
#: 420 to 590 s of active time for a whole stage; the limits hold while the run's
#: ``enforce_budgets`` setting is on, and the owner sets their values once the baseline is measured
#: on the harness spans.
BUDGETS = Budgets(stage_s=1800, call_s=120, task_s=180)


def build_spec() -> EngineSpec:
    harness = HarnessSpec(
        engine_key=ENGINE_KEY,
        repair_turns=12,
        version=_version(),
        contract=CONTRACT,
        prelude=ROUND_PRELUDE,
        recover=judging.finish_derivation,
        tools=engineer_tools(),
        calls=(INTERPRET_CALL, explore.CODE_CALL, explore.DIRECTIONS_CALL),
        budgets=BUDGETS,
        agent_views={**AGENT_VIEWS, "tree": explore.shown},
        views_only=True,
        actions=ACTIONS,
        checkpoints=CHECKPOINTS,
        guards=GUARDS,
        reviewers=[SKEPTIC],
        # the bundle is reviewed once, before the researcher is asked to accept a claim, so a
        # finding reaches the question while the answer can follow it, and the agent answers each
        # challenge first; a locked result has no repair, so the findings join the question and
        # are never sent back to the agent. The end of the stage reviews the same version only
        # when no claim question was reached.
        reviewed_actions={ACCEPT_CLAIM.name: BEFORE_CLAIM},
        keep_findings_as_risks=lambda ws: True,
        review_records=decisions_of,
        # a locked result has no record the agent may change: it keeps each with its reason
        answer_with_tools=False,
        activity_types=[programs.PROGRESS, search.DROPPED, explore.NODE_ADDED],
        system_prompt=SYSTEM_PROMPT,
        system_prompt_for=system_prompt_for,
        handoff=(names.BUNDLE_FILE, names.BUNDLE),
        build_handoff=explore.build_bundle,
        input_schemas=[
            names.SNAPSHOT,
            names.PLAN,
            names.LOCK,
            names.EXP_PLAN,
            names.DATASET_FILE,
            names.LITERATURE,
        ],
        # the lock is read in a confirm round only; an explore round locks nothing
        required_input_schemas=[names.SNAPSHOT, names.PLAN],
        settings_model=ExecutionSettings,
        review_object=BEFORE_CLAIM,
        fix=no_fix,  # see review.py: a blocking finding is kept as a known risk
        gaps=explore.gaps_for(_gaps),
        outputs=[
            (
                names.RECORDS_FILE,
                names.RECORDS,
                explore.output_for(handoff.build_records, explore.build_records),
            ),
            (
                names.RESULTS_FILE,
                names.RESULTS,
                explore.output_for(handoff.build_results_md, explore.build_results_md),
            ),
            (
                names.FINDING_FILE,
                names.FINDING,
                explore.output_for(handoff.build_finding_md, explore.build_finding_md),
            ),
            (names.STORY_FILE, names.STORY, explore.output_for(story.build_story)),
            (
                result_package.PACKAGE_FILE,
                result_package.PACKAGE_SCHEMA,
                explore.output_for(result_package.build_package),
            ),
            (explore.TREE_FILE, explore.TREE_SCHEMA, explore.tree_json),
            (explore.TREE_MD_FILE, explore.TREE_MD_SCHEMA, explore.tree_markdown),
        ],
    )
    return to_engine_spec(harness)
