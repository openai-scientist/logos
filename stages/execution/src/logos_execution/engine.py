"""The execution engine: one agent, the Engineer, investigates the locked plan on the data in a
single session. Read this file to know the whole flow.

    prelude (code) -> session of the agent -> assembly (code)

Code runs the prelude (``prelude.py``): it reads the snapshot, the plan and the lock, checks that
the plan is the locked plan on the data it was planned for, asks the data again what the design
asked, and computes every program on the confirmation part. Each result goes to the Platform's
envelope; the workspace keeps only its receipt, so the Engineer never sees a confirmatory
estimate before the unseal (S2).

The session is one ``run_agent`` with no task-specific turn or time cap. It uses the run's budget
and ends at the agent's own ``finish`` or a technical stop. The Engineer picks the method, the
order, when to ask for the unseal and when to stop. The tools compute, store and keep the rules.
The researcher's decisions are asked by their tools: ``request_unseal``, ``accept_claim``
and, in an explore round, ``choose_findings``. A tool that computes names its computation in the
trace.

Every way the session stops goes to ``assembly.assemble``, which publishes the bundle, the
records, ``results.md``, ``finding.md``, the story and the result package from the workspace as it
stands, and states what the stop left open. A pause or a provider outage ends nothing: the log
keeps the work and a rerun continues it.

A plan with ``row_mode`` "explore" is another round: no lock check, no envelope post, no unseal.
The Engineer analyses on the exploration rows (``analyze``, ``explore.py``, ``tree.py``) and ends
with ``choose_findings``: it proposes the findings to confirm, or none, with its reasons, and the
researcher approves or changes the proposal.
"""

from __future__ import annotations

import asyncio
from importlib import metadata
from typing import Any, Literal

from logos_contract import Phase
from logos_contract.language import NAMES
from logos_engine import (
    AgentLimits,
    Compaction,
    EngineSpec,
    Finish,
    RunContext,
    Step,
    StepResult,
    carried,
    run_agent,
)
from logos_engine.agent_trace import trace_of
from logos_engine.budget import StageCapReached
from logos_engine.harness import Workspace, policy_for
from logos_engine.harness.actions import answer_logger
from logos_engine.harness.clock import StageClock
from logos_engine.harness.journal import Journal
from logos_engine.harness.spec import HarnessSettings
from pydantic import BaseModel, Field

from logos_execution import (
    assembly,
    explore,
    investigation,
    investigators,
    judging,
    live_events,
    names,
    programs,
    search,
    tree,
)
from logos_execution.assembly import SessionEnd
from logos_execution.prelude import PRELUDE
from logos_execution.settings import ExecutionSettings
from logos_execution.tools import session_tools
from logos_execution.tools.acceptance import ACCEPT_CLAIM
from logos_execution.tools.ask import ask_context
from logos_execution.tools.choose import KEY as CHOICE_KEY
from logos_execution.tools.common import words_refusal
from logos_execution.tools.unseal import UNSEAL
from logos_execution.workspace import plan_of, put, sealed

ENGINE_KEY = names.ENGINE_KEY
#: The workspace object that holds what each hypothesis's investigator wrote (a parallel round).
NOTES = "investigator_notes"
SESSION = "investigate"
AGENT = "engineer"

SYSTEM_PROMPT = """\
You are the Engineer. You investigate, in one session, the questions in the analysis plan
and say honestly how far the evidence goes. Code computes, stores and
keeps the access rules; you choose the method, the order, when to ask for the unseal and when to
stop. Numbers, verdicts, flags, grades, E-values, the replication package and every file come
from code, never from your text. You never see a data row.

In a confirm round code checks the lock, rehearses the design and posts planned computations on
the confirmation rows to the Platform's envelope. You see only receipts until the results are
unsealed. A mismatch with the locked plan appears in "blind_end".

The objects, read with read_object: "snapshot", "plan", "lock", "lock_check", "dry_runs" (how
each program runs, never an estimate), "branches", "drift", "envelope" (a receipt per posted
program, or an error), "deviations", and after the unseal "results", "verdicts", "flags",
"grades", "evalues", "replication", "replicator", "rival_tests", "redesigns", "post_hoc",
"interpretation", "claim_acceptances", "findings", "search". In an explore round "tree" is the
experiment tree and "finding_choice" the researcher's choice.

What you can do:
- analyze runs analysis code you write in the sandbox (or, in an explore round, the plan's program
  through the registry) on the exploration rows only, and returns the held-out diagnostics and the
  estimate there. An estimate on those rows is exploratory: it changes no verdict. Try approaches
  that differ in kind, compare them, and say in the note what each does differently; an error comes
  back as its type, line and phase, and you debug it with parent_id. Test what could undo the
  claim: a rival of the plan, a negative control, a signal that does not fit. Steer by the science,
  never toward a larger effect or a smaller p: the winner of many tries is optimistic.
- run_locked puts one computation on the confirmation rows into the envelope: an approach you
  analysed (computed once, reported next to the locked result, never replacing it), or a locked
  program whose first computation failed. A posted result is final.
- request_unseal asks the researcher and, only with their approval, opens the results; code then
  judges each hypothesis, validates and reruns every program. A flag never changes a verdict: it
  is a limit that bears on the claim. Do not argue with a verdict: report it.
- After the unseal: recompute, diagnostics, power and evidence_state read what code computed of a
  main result; post_hoc runs a variant on the confirmation rows (a lead, never a verdict, and it
  asks nobody); redesign tests one changed design on the reserve rows and deviate records a
  departure that changes what the lock confirms, and each asks the researcher first, because a
  change to the lock is a new lock: without their approval it is "not approved" and nothing new
  runs; interpret writes a reading of each main result in one checked model call.
- record_finding records what you found, in your words, with every number as a {{ref:H1.estimate}}
  mark that code fills. accept_claim proposes that the researcher accepts a final claim: they
  approve with one sentence of their own, and you never write it or accept for them.
- ask_researcher puts a question of your own when a wrong guess would change the study.
  project_brief, project_records and project_request reach the project's earlier work; an
  "open_question" entry of "research_ledger" whose subject starts with "project_request:" is a
  request another stage raised to this one: act on it or decline it, and close it with
  project_request_settle (its request_id is the entry id after "project_request:") and your reason.
  note keeps
  what you must not lose in a long session.

In an explore round identify the result that matters to the research question and investigate why
it changes across analyses. Work from the investigation view; the
planned forks are a starting point. The tree's "contrasts" give the range of each hypothesis's
estimates, the nodes whose sign is not the planned one, and the covariates each node keeps, drops
or adds. When the sign or the size moves between nodes, ask which covariate does it and why, and
test that reading: analyze with your own code stratifies by a categorical column or refits with
one covariate at a time, and describe shows the estimate per level of a column, the difference
between levels with its interval, or the shape of a distribution on the exploration rows; diagnose
reads the leverage, residuals, influence, spread and functional form of a hypothesis's program.
Every result names the quantity it returns: for your own code say in estimand what your analyze
returns (the term or contrast, its reference group, its population), and code records the
expression it returns beside your words. The object "investigation" lists, for each hypothesis, the
results so far with their quantities, the checks computed, the plan's comparisons and rivals with
what each predicts and whether a node ran it, and the limits of the table. An estimate that moves
with one covariate is a finding for the researcher in its own right; say what moves it and how sure
that reading is. Lock checks and confirmation receipts belong to the confirm round. Use analyze
with the fork name to run a planned comparison when it can distinguish explanations. For an
association or effect estimate, compare models targeting the same quantity and eligible rows.
Justify the adjustment using timing, overlap and the explanations each variable could represent.
Held-out error measures prediction. A variable influenced by exposure or outcome may improve that
score and still bias the estimate. When timing cannot be established, say which conclusions it
limits and what observation would distinguish them. End with choose_findings once, opening with
the most informative result and its supporting nodes, then the findings you propose to confirm,
or none, and your reasons. Their reply takes precedence when they answer. In auto your choice is
recorded as yours. The researcher decides whether to lock it. Before you choose, look at what the
choice rests on. When it rests on a fact only the researcher knows (the plan's decisions show
which records come from a source or the researcher and which are only proposed), such as when a
column was recorded that moves the estimate, put that question with ask_researcher first and weigh
the answer; do not propose stopping for a question you never put. A question the researcher already
answered at an earlier step (the task lists them, "unknown" included) is not put again: ask only
when you find a contradiction that was not there when they answered, and say which; when they said
"unknown", go on with the conservative reading and say so. In note of finish, say what you
checked and why you stop.

Write every sentence for the researcher in the run language, with a number only as a {{ref:...}}
mark. When a tool refuses with a reason, act on that reason. Finish with reason "done" when the
work is complete: in a confirm round the results are unsealed (or the run ended before the
unseal), in an explore round the findings are chosen. Finish with "open" and say what is left when
the researcher did not open the results or accept a claim, and with "cannot" when no tool of yours
can go on. What stays open is published as a stated gap, never hidden."""


class Ended(BaseModel):
    reason: Literal["done", "cannot", "open"] = Field(
        description="done: the work is complete. open: something is left that needs the "
        "researcher or more work. cannot: no tool of yours can go on."
    )
    note: str = Field(
        "",
        max_length=800,
        description="What you checked and why you stop (done), what is left open (open) or why "
        "you cannot go on (cannot), in the language of the run; a number only as a {{ref:...}} "
        "mark. Required unless the reason is done.",
    )


def _version() -> str:
    try:
        return metadata.version("logos-execution")
    except metadata.PackageNotFoundError:
        return "0+unknown"


def finish_problems(ws: Workspace):
    """The check of the agent's finish: ``done`` rests on the state the run holds."""

    def check(ended: Ended, trace: Any) -> list[str]:
        problems = []
        if ended.reason != "done" and not ended.note.strip():
            problems.append("say what is left open, or why you cannot go on, in note")
        if ended.note and (reason := words_refusal(ws, ended.note)):
            problems.append(reason)
        if ended.reason == "done" and not ws.get("blind_end"):
            if tree.explore_round(ws):
                if ws.get(CHOICE_KEY) is None:
                    problems.append(
                        "the findings to confirm are not chosen: propose them with choose_findings"
                    )
            elif sealed(ws):
                problems.append(
                    "the results are sealed: call request_unseal, or finish with reason open if "
                    "the researcher did not open them"
                )
        return problems

    return check


#: The prelude of a round. A confirm round runs every step as ever. An explore round reads the
#: inputs, then fixes the rows the experiment tree reads (``explore.py``): it checks no lock, posts
#: nothing to the envelope and never unseals.
ROUND_PRELUDE = [
    PRELUDE[0],
    *[explore.confirm_only(step) for step in PRELUDE[1:]],
    explore.start_tree,
]


def _prelude(ctx: RunContext, ws: Workspace) -> None:
    for step in ROUND_PRELUDE:
        step(ctx, ws)


def _task(ctx: RunContext, ws: Workspace, notes: dict[str, str] | None = None) -> str:
    language = NAMES.get(ctx.language, ctx.language)
    instructions = (
        "This is an explore round. Start from the facts below, then follow the evidence on the "
        "exploration rows. Read investigation for the full record of a result or rival when "
        "needed, and plan for the details of a comparison you are considering."
        if tree.explore_round(ws)
        else 'This is a confirm round. Read "plan", "lock_check" and "envelope", then investigate.'
    )
    ids = ", ".join(h["id"] for h in plan_of(ws).hypotheses)
    head = ""
    if tree.explore_round(ws):
        try:
            head = "\n\n" + investigation.task_head(ws)
        except Exception:  # noqa: BLE001 - facts that cannot be read leave the task without them
            head = ""
    heard = ""
    if notes:
        lines = "\n".join(f"- {hid}: {note}" for hid, note in notes.items())
        heard = (
            "\n\nAn investigator of each hypothesis has already run its planned program and "
            "comparisons and followed the evidence on the exploration rows; the tree holds every "
            "analysis. Their notes:\n" + lines + "\nYou consolidate: compare what crosses "
            "hypotheses, follow up what the notes leave open, ask the researcher once and propose "
            "the findings."
        )
    earlier = carried.block(ws.get("snapshot") or {}, ctx.language)
    earlier = f"\n\n{earlier.rstrip()}" if earlier else ""
    said = f"The language of the run is {language}. The plan names {ids}."
    return f"{said} {instructions}{earlier}{head}{heard}"


async def _investigators(ctx: RunContext, ws: Workspace, clock: StageClock) -> dict[str, str]:
    """The notes of the hypotheses' investigators. They are kept in the workspace, so a rerun hands
    the Engineer the task it had."""
    kept = ws.get(NOTES)
    if kept is not None:
        return dict(kept)
    ids = investigators.wanted(ctx, ws)
    notes = await investigators.investigate(ctx, ws, clock, SYSTEM_PROMPT, ids) if ids else {}
    put(ws, NOTES, notes)
    return notes


async def _investigate(
    ctx: RunContext, ws: Workspace, clock: StageClock, notes: dict[str, str]
) -> tuple[SessionEnd, Any]:
    """The session of the agent and how it ended; a pause or a provider outage propagates."""
    window = ctx.settings.context_window_tokens
    try:
        result = await run_agent(
            ctx,
            AGENT,
            key=AGENT,
            role="stage",
            system=SYSTEM_PROMPT,
            task=_task(ctx, ws, notes),
            frame_results=True,
            tools=session_tools(ws),
            finish=Finish(Ended, finish_problems(ws)),
            limits=AgentLimits(max_turns=None, max_tokens=max(1, ctx.budget.remaining)),
            clock=clock.active_s,
            parallel_reads=ctx.settings.concurrency > 1,
            compaction=(
                Compaction(window, ctx.settings.compact_at, ctx.settings.compact_keep_turns)
                if window is not None
                else None
            ),
        )
    except StageCapReached:
        return SessionEnd(assembly.BUDGET, stopped="stage_cap"), None
    if result.output is not None:
        ended = result.output
        return SessionEnd(ended.reason, ended.note, result.stopped), result
    why = result.reason or "; ".join(result.problems)
    reason = {
        "tokens": assembly.BUDGET,
        "time": assembly.TIME,
        "error": assembly.ERROR,
    }.get(result.stopped, assembly.NO_PROGRESS)
    return SessionEnd(reason, why, result.stopped), result


async def run_session(ctx: RunContext) -> StepResult:
    journal = Journal.open(ctx, None)
    ctx.bind_answer_log(answer_logger(ctx, journal, policy_for(ctx.request), ctx.step_key))
    ws = Workspace(ctx, journal)
    ctx.bind_ask_context(lambda: ask_context(ws))
    state = journal.state
    clock = StageClock(ctx, state.active_s)
    if not state.prelude_done:
        # off the event loop, as a tool runs: a step may wait on a Platform call
        await asyncio.to_thread(_prelude, ctx, ws)
        state.prelude_done = True
        journal.save()
    # a run cut after the unseal and before the judging finishes the judging here
    await asyncio.to_thread(judging.finish_derivation, ctx, ws)
    notes = await _investigators(ctx, ws, clock)
    end, result = await _investigate(ctx, ws, clock, notes)
    state.active_s = clock.active_s()
    journal.save()
    await asyncio.to_thread(judging.finish_derivation, ctx, ws)
    if explore_open(ws):
        explore.end_tree(ws, f"the session ended: {end.reason}")
    elif tree.explore_round(ws) and end.reason == assembly.DONE:
        explore.state_stop(ws, end.note)
    trace = investigators.merged_trace(ctx, trace_of(ctx, AGENT), list(notes))
    if trace is not None:
        ctx.write(names.TRACE_FILE, trace.model_dump(mode="json"))
    return await asyncio.to_thread(assembly.assemble, ctx, ws, end)


def explore_open(ws: Workspace) -> bool:
    """An explore round whose tree is still open when the session ends: it ends there, with the
    stop as its stated limit."""
    return tree.explore_round(ws) and not tree.ended(ws)


class _Settings(ExecutionSettings, HarnessSettings):
    """The settings of a run: the stage's own and those every engine takes. ``concurrency`` is how
    many hypotheses an explore round investigates at once (1: the Engineer alone). The sandbox
    holds two jobs and the model client eight calls, so three keeps both below their limit."""

    concurrency: int = Field(3, ge=1, le=8)


def build_spec() -> EngineSpec:
    return EngineSpec(
        engine_key=ENGINE_KEY,
        version=_version(),
        steps=[Step(SESSION, "Investigate the locked plan", Phase.drafting, run_session)],
        primary_artifact=assembly.PRIMARY[0],
        output_schemas=assembly.output_schemas(),
        input_schemas=[
            names.SNAPSHOT,
            names.PLAN,
            names.LOCK,
            names.EXP_PLAN,
            names.DATASET_FILE,
            names.LITERATURE,
            names.HYPOTHESIS_SET,
            names.TREE,
        ],
        # the lock is read in a confirm round only; an explore round locks nothing
        required_input_schemas=[names.SNAPSHOT, names.PLAN],
        activity_types=[
            f"{ENGINE_KEY}.span",
            programs.PROGRESS,
            search.DROPPED,
            explore.NODE_ADDED,
            live_events.LIVE_VIEW,
        ],
        settings_model=_Settings,
        researcher_decisions=frozenset({UNSEAL.name, ACCEPT_CLAIM}),
    )
