"""The execution engine: run the locked plan on the data and judge each result by code, on the
common stage harness. Read this file to know the whole flow.

    lock check -> rehearsal -> dry runs -> confirmatory and robustness results posted to the
    envelope -> unseal -> judge, validate, rerun -> rival tests -> bundle

Code runs the prelude (``prelude.py``): it reads the snapshot, the plan and the lock, checks that
the plan is the locked plan on the data it was planned for, asks the data again what the design
asked, and computes every program on the confirmation part. Each result goes to the Platform's
envelope; the workspace keeps only its receipt, so the agent (the Engineer) never sees a
confirmatory estimate before the unseal. An agent repairs one contract item at a time with the
tools of ``tools/``; every item is a check on the workspace (``items.py``). The run ends when no
item is red or the budget is spent; what is still open is published as a gap.

``request_unseal`` opens the results. Code then judges each hypothesis by the locked
interpretation table, flags and grades it, runs the external validation and reruns every program
to compare hashes (``judging.py``). ``handoff.py`` builds the published files: the evidence bundle
with one finding per hypothesis, ``records.json`` and ``results.md``.

A plan with ``row_mode`` "explore" is another round: no lock check, no envelope post, no unseal.
The Engineer grows an experiment tree on the exploration rows with ``grow_tree`` (``explore.py``,
``tree.py``): it picks the stage, the directions and when to end, and code makes every node. The
stage publishes the bundle with ``research_tree``, ``research_tree.json`` and
``research_tree.md``. The round ends with ``choose_findings``: the Engineer proposes 0 to 2
findings to confirm with its reasons, the researcher approves or changes the proposal, and with
none the files it wrote (``records.json``, ``results.md``, ``finding.md``, labelled
exploratory) are the package.
"""

from __future__ import annotations

from importlib import metadata

from logos_engine import EngineSpec
from logos_engine.harness import Budgets, HarnessSpec, Workspace, no_fix, to_engine_spec

from logos_execution import (
    explore,
    handoff,
    judging,
    names,
    prelude,
    programs,
    search,
    story,
    words_vi,  # noqa: F401
)
from logos_execution.checkpoints import CHECKPOINTS
from logos_execution.items import CONTRACT
from logos_execution.prelude import PRELUDE
from logos_execution.report import result_package
from logos_execution.review import BEFORE_CLAIM, SKEPTIC, decisions_of
from logos_execution.settings import ExecutionSettings
from logos_execution.tools import ACTIONS, engineer_tools
from logos_execution.tools.acceptance import ACCEPT_CLAIM
from logos_execution.tools.interpret import CALL as INTERPRET_CALL
from logos_execution.workspace import AGENT_VIEWS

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
"envelope" (one receipt per posted program, or an error), "deviations", and after the unseal
"unseal", "results", "verdicts", "flags", "grades", "evalues", "replication", "replicator",
"redesigns", "post_hoc", "rival_tests", "interpretation" and "claim_acceptances". In an explore
round the object "tree" is the experiment tree and "finding_choice" the researcher's choice. Read
with read_object only what the item at hand needs; contract_status tells what is missing.

Order of work:"""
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
- Right after the unseal code tests each rival explanation the plan names ("rival_tests"):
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
- interpret writes a scientific reading of each main result in one model call. Call it once
  the results are judged and you have read the verdicts, flags, replication and rival tests; call
  it again when it published no reading. The reference of an explanation names a record of its
  own hypothesis, and no explanation holds a number outside a mark of a fact. It changes no
  verdict, grade or tier.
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
- In an explore round you grow the experiment tree on the exploration rows with grow_tree: read
  the object tree between calls, pick the stage, give your own directions for the explore stage,
  and end the tree when more nodes would not help. Code makes each node, counts every test and
  ranks a hypothesis's nodes by held-out prediction error; steer by the science, never toward a
  larger effect or a smaller p. Test what could undo the claim: a rival of the plan (the object
  plan lists each hypothesis's rivals and why each was put forward), a negative control, a signal
  in the tree that does not fit (two nodes that disagree, a sign that flips). The node cap is a
  budget, not a target. Once the tree has ended, call choose_findings exactly once with your
  proposal of 0 to 2 findings and your reasons: the researcher approves it or changes it, and the
  round ends only after that choice exists. Their reply is the choice, never your proposal. You
  write your reasons for the choice, and the explanation of accept_claim, in the run language
  yourself, with a number only as a {{ref:...}} mark.

When a tool refuses with a reason, act on that reason. When no tool of yours can repair an item,
say so with cannot_repair; in a task for an outcome, name that item. Finish when the item or
the outcome you were given is met: an outcome is met when each of its items is green or not
applicable. In a task for an outcome, finish also when code has a call ready for a red item
of it: code makes that call next, not you."""

SYSTEM_PROMPT = _HEAD + _REST


def _version() -> str:
    try:
        return metadata.version("logos-execution")
    except metadata.PackageNotFoundError:
        return "0+unknown"


def _gaps(ws: Workspace) -> list[str]:
    return [
        *prelude.blind_gaps(ws),
        *result_package.package_gaps(ws),
    ]


#: The prelude of a round. A confirm round runs every step as ever. An explore round reads the
#: inputs, then fixes the rows the experiment tree reads (``explore.py``): it checks no lock, posts
#: nothing to the envelope and never unseals, and the Engineer grows the tree with ``grow_tree``.
ROUND_PRELUDE = [
    PRELUDE[0],
    *[explore.confirm_only(step) for step in PRELUDE[1:]],
    explore.start_tree,
]


#: The time limits of the stage in seconds. The baseline of the runs before the harness upgrade is
#: 420 to 590 s of active time for a whole stage; the limits hold while the run's
#: ``enforce_budgets`` setting is on, and the owner sets their values once the baseline is measured
#: on the harness spans. An explore round's tree used to grow in the prelude, outside every task
#: limit; the Engineer now grows it inside the task of the tree item, so the stage and the task
#: get the time of that work (a node runs up to a model call and a runner job).
BUDGETS = Budgets(stage_s=3600, call_s=120, task_s=900)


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
        guards=[],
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
        handoff=(names.BUNDLE_FILE, names.BUNDLE),
        build_handoff=explore.build_bundle,
        input_schemas=[
            names.SNAPSHOT,
            names.PLAN,
            names.LOCK,
            names.EXP_PLAN,
            names.DATASET_FILE,
            names.LITERATURE,
            names.TREE,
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
