"""One investigator for each hypothesis, side by side, before the Engineer consolidates.

An explore round spends most of its time on analyses that never read each other: the planned
program of a hypothesis, its comparisons, the code that tests what could undo it, the diagnostics
and the descriptions of the exploration rows. One Engineer does them one after another, a turn
each. Here every hypothesis has an investigator that does the same work on its own hypothesis, and
up to ``concurrency`` investigators run at once. Then the Engineer's session starts as ever, with
the investigators' notes in its task. It compares what crosses hypotheses (the adjustment, the
flags, the order and the scale of a column), follows up what the notes leave open, asks the
researcher once and proposes the findings.

An investigator has the tools that read and compute on the exploration rows (``read_object``,
``analyze``, ``describe``, ``diagnose``, ``note`` and the project's reads) and none that asks the
researcher, proposes a finding or touches the envelope; a call that names another hypothesis is
refused. Nodes are stored under the workspace lock with an id each (``explore.analyze_node``), so
the tree is the one record of every analysis and each node says which hypothesis it tests.
"""

from __future__ import annotations

import asyncio
import dataclasses
from typing import Any

from logos_engine import AgentLimits, Compaction, Finish, RunContext, Tool, run_agent
from logos_engine.agent_trace import AgentTrace, ToolStats, trace_of
from logos_engine.harness import Workspace
from logos_engine.harness.clock import StageClock
from pydantic import BaseModel, Field

from logos_execution import tree
from logos_execution.tools import session_tools
from logos_execution.tools.common import refuse, words_refusal
from logos_execution.workspace import plan_of

#: The tools an investigator is given: those that read or compute on the exploration rows.
TOOLS = frozenset(
    {"read_object", "analyze", "describe", "diagnose", "note", "project_brief", "project_records"}
)
#: The tools whose calls name a hypothesis; an investigator may call them for its own only.
OWN_HYPOTHESIS = frozenset({"analyze", "describe", "diagnose"})
KEY = "engineer"

PREFACE = """\
You are the investigator of hypothesis {hid}. Investigators of the other hypotheses of the plan
work at the same time on their own, on the same exploration rows. Investigate {hid} as the
Engineer would, the planned program and its comparisons first, then what could undo or explain the
result. Call analyze, describe and diagnose for {hid} only. You cannot ask the researcher or
propose findings: the Engineer who follows reads every investigator's note and the whole tree,
compares what crosses hypotheses, asks once and proposes. Finish with reason "done" and say in
note what you found, what you checked, and what crosses to other hypotheses or is left open (the
node ids). The rest of the instructions below are the Engineer's, and apply as they say.

"""


class Investigated(BaseModel):
    note: str = Field(
        "",
        max_length=1200,
        description="What you found for your hypothesis, what you checked and what is left open "
        "or crosses to another hypothesis, in the language of the run; a number only as a "
        "{{ref:...}} mark, a node by its id.",
    )


def own_only(tool: Tool[Any], hid: str) -> Tool[Any]:
    """``tool`` that refuses a call naming another hypothesis than ``hid``."""
    run = tool.run

    def only(ctx: RunContext, args: Any) -> Any:
        named = getattr(args, "hypothesis_id", hid)
        if named != hid:
            return refuse(f"you investigate {hid}; {named} has its own investigator")
        return run(ctx, args)

    return dataclasses.replace(tool, run=only)


def tools_of(ws: Workspace, hid: str) -> list[Tool[Any]]:
    return [
        own_only(t, hid) if t.name in OWN_HYPOTHESIS else t
        for t in session_tools(ws)
        if t.name in TOOLS
    ]


def wanted(ctx: RunContext, ws: Workspace) -> list[str]:
    """The hypotheses that get an investigator: all of them, when the round explores, the tree
    reads rows and the stage runs more than one thing at once; none otherwise."""
    if not tree.explore_round(ws) or tree.ended(ws) or not tree.state(ws)["rows"]:
        return []
    if getattr(ctx.settings, "concurrency", 1) < 2:
        return []
    ids = [h["id"] for h in plan_of(ws).hypotheses]
    return ids if len(ids) > 1 else []


def _check(ws: Workspace):
    def check(done: Investigated, trace: Any) -> list[str]:
        if done.note and (reason := words_refusal(ws, done.note)):
            return [reason]
        return []

    return check


async def _one(
    ctx: RunContext, ws: Workspace, clock: StageClock, system: str, hid: str
) -> tuple[str, Any]:
    window = ctx.settings.context_window_tokens
    language = ctx.language
    result = await run_agent(
        ctx,
        f"{KEY}-{hid}",
        key=f"{KEY}-{hid}",
        role="stage",
        system=PREFACE.format(hid=hid) + system,
        task=(
            f"The language of the run is {language}. Investigate {hid} on the exploration rows. "
            'Read "plan" for its hypothesis, program and comparisons, then follow the evidence.'
        ),
        frame_results=True,
        tools=tools_of(ws, hid),
        finish=Finish(Investigated, _check(ws)),
        limits=AgentLimits(max_turns=None, max_tokens=max(1, ctx.budget.remaining)),
        clock=clock.active_s,
        parallel_reads=True,
        compaction=(
            Compaction(window, ctx.settings.compact_at, ctx.settings.compact_keep_turns)
            if window is not None
            else None
        ),
    )
    if result.output is not None:
        return hid, result.output.note or "done"
    return hid, f"did not finish ({result.stopped}): {result.reason or '; '.join(result.problems)}"


async def investigate(
    ctx: RunContext, ws: Workspace, clock: StageClock, system: str, ids: list[str]
) -> dict[str, str]:
    """The note of each hypothesis's investigator, run at most ``concurrency`` at a time. A pause,
    a provider outage or a spent budget of one ends them all, after the others stopped."""
    gate = asyncio.Semaphore(max(1, getattr(ctx.settings, "concurrency", 1)))

    async def run(hid: str) -> tuple[str, Any]:
        async with gate:
            return await _one(ctx, ws, clock, system, hid)

    done = await asyncio.gather(*(run(h) for h in ids), return_exceptions=True)
    for outcome in done:
        if isinstance(outcome, BaseException):
            raise outcome
    return dict(done)  # type: ignore[arg-type]


def merged_trace(ctx: RunContext, main: AgentTrace | None, ids: list[str]) -> AgentTrace | None:
    """The session trace of the stage: the Engineer's, with the turns, tokens and tool calls of the
    investigators added."""
    parts = [t for h in ids if (t := trace_of(ctx, f"{KEY}-{h}")) is not None]
    if main is None or not parts:
        return main
    merged = main.model_copy(deep=True)
    for part in parts:
        merged.turns += part.turns
        merged.prompt_tokens += part.prompt_tokens
        merged.completion_tokens += part.completion_tokens
        merged.charged_tokens += part.charged_tokens
        merged.compactions += part.compactions
        merged.model_ms += part.model_ms
        merged.tools_ms += part.tools_ms
        if part.cached_tokens is not None:
            merged.cached_tokens = (merged.cached_tokens or 0) + part.cached_tokens
        for name, stats in part.tools.items():
            into = merged.tools.setdefault(name, ToolStats())
            into.calls += stats.calls
            into.errors += stats.errors
    return merged
