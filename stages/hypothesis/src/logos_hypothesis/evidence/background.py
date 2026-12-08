"""A review round that runs beside the agent's own reasoning.

``review_round`` holds the agent for the whole round: the search waits for the slowest source, the
screening and the reading follow, and the agent can do nothing else. ``start_review_round`` starts
the same round (the same function, with the same arguments) as a task of the run and returns at
once; the agent drafts hypotheses, rivals and dispositions meanwhile, and ``await_review_round``
brings the result back. The round and the agent write different objects; what could collide is
refused while the round runs (``WHILE_RUNNING``), and the tools that fix the study on the
evidence (``UNTIL_READ``) wait until the agent has read what the round found, so no selection is
made on evidence that is old or unread. That is a state the agent is told, not a new gate: the
result says which hypotheses the new cards bear on, and the agent judges them again.

State is the workspace object ``review_job`` (what started, when, the state before, the result and
whether it was read), so a stop in the middle is seen on a rerun: a round whose task is gone is
``interrupted``, and ``review_round`` with no queries goes on from where it stopped."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable
from dataclasses import replace
from datetime import UTC, datetime
from typing import Any

from logos_contract.actions import ActionGroup, ActionType
from logos_engine import Tool
from logos_engine.context import RunContext
from logos_engine.harness import (
    Actor,
    CheckResult,
    HarnessTool,
    Workspace,
    calling_actor,
    current_workspace,
)
from pydantic import BaseModel, Field

from logos_hypothesis.evidence.models import kept_for
from logos_hypothesis.evidence.review_round import ReviewRoundArgs, _review_round
from logos_hypothesis.evidence.round_synthesis import round_synthesis
from logos_hypothesis.literature.models import LiteraturePort

#: The workspace object: the round that runs or ran beside the agent.
JOB = "review_job"
START_ROUND = "start_review_round"
AWAIT_ROUND = "await_review_round"
AWAIT_ACTION = ActionType(name="hypothesis.await_review_round", group=ActionGroup.read_compute)

#: Tools that write what the round writes or read what it is still changing: refused while a round
#: runs. The round's own objects are the records, screening, cards, appraisals and the map.
WHILE_RUNNING = frozenset(
    {
        "select_set",
        "record_gap_choice",
        "build_map",
        "write_brief",
        "synthesise_effects",
        "review_round",
        START_ROUND,
        "chase_citations",
        "write_protocol",
        "lock_protocol",
    }
)
#: Tools that refuse the agent until the result of an ended round is read.
UNTIL_READ = frozenset({"select_set", "review_round", START_ROUND})

#: Running rounds of this process, by workspace: the object says a round runs, this says its task
#: is alive.
_TASKS: dict[int, asyncio.Future[None]] = {}


def _alive(ws: Workspace) -> bool:
    task = _TASKS.get(id(ws))
    return task is not None and not task.done()


def _job(ws: Workspace) -> dict[str, Any] | None:
    job = ws.get(JOB)
    return job if isinstance(job, dict) else None


def blocked(ws: Workspace, tool: str, by_agent: bool = True) -> str | None:
    """Why ``tool`` is refused now because of the round beside the agent, or ``None``."""
    job = _job(ws)
    if job is None:
        return None
    if job["status"] == "running" and tool in WHILE_RUNNING:
        return (
            f"review round {job['seq']} is still running: its evidence is not in, and {tool} "
            f"would write beside it or rest on evidence that is about to change. Work on what "
            f"does not need it (drafts, rivals, dispositions), or call {AWAIT_ROUND}."
        )
    if job["status"] != "running" and not job.get("read") and tool in UNTIL_READ and by_agent:
        return (
            f"review round {job['seq']} ended and you have not read what it found: call "
            f"{AWAIT_ROUND}, then judge which of your hypotheses its new cards bear on, before "
            f"{tool}."
        )
    return None


def unfinished(ws: Workspace) -> str:
    """Why an agent task may not finish: a round still running, or its result unread."""
    job = _job(ws)
    if job is None or job.get("read") and job["status"] != "running":
        return ""
    if job["status"] == "running":
        return f"review round {job['seq']} is still running: call {AWAIT_ROUND} and read it"
    return f"review round {job['seq']} ended and its result is not read: call {AWAIT_ROUND}"


def gaps(ws: Workspace) -> list[str]:
    """A round whose result nobody read is a stated limit of the stage."""
    job = _job(ws)
    if job is None or job.get("read") or job["status"] == "running":
        return []
    return [f"review round {job['seq']} ended ({job['status']}) and its result was never read"]


def stage_line(ws: Workspace) -> str | None:
    """The state of the round for the count of the stage, as one line."""
    job = _job(ws)
    if job is None:
        return None
    if job["status"] == "running":
        return f"- review round {job['seq']}: running since {job['started_at']}, not read"
    return f"- review round {job['seq']}: {job['status']}, " + (
        "read" if job.get("read") else "its result is not read yet"
    )


class AwaitArgs(BaseModel):
    wait: bool = Field(
        True,
        description="True waits until the round ends and gives its result. False only says how "
        "far it is, and leaves it running.",
    )


def _now() -> str:
    return datetime.now(UTC).strftime("%H:%M:%S")


def _plain(value: Any) -> Any:
    return json.loads(json.dumps(value, default=str))


def _state_before(ws: Workspace) -> dict[str, Any]:
    return {
        "before": {
            s["record_id"]: sorted(kept_for(s)[0] or [""])
            for s in ws.get("screening") or []
            if s["include"]
        },
        "cards_before": sorted(c["card_id"] for c in ws.get("cards") or []),
        "hypotheses_at_start": [h["id"] for h in ws.get("hypotheses") or []],
    }


async def _run(
    ctx: RunContext,
    ws: Workspace,
    args: ReviewRoundArgs,
    blocking: Callable[[RunContext, ReviewRoundArgs], Any],
) -> None:
    try:
        result = await blocking(ctx, args)
        status = "failed" if isinstance(result, dict) and "error" in result else "done"
    except asyncio.CancelledError:
        raise
    except Exception as exc:  # noqa: BLE001 - the agent reads why the round stopped
        status = "failed"
        result = {
            "error": f"the round stopped: {type(exc).__name__}: {exc}",
            "kept": "what the round stored stays; review_round with no queries goes on from it",
        }
    finished = {"status": status, "result": _plain(result), "finished_at": _now()}
    ws.update(JOB, lambda job: {**(job or {}), **finished}, Actor.code)


def _progress(ws: Workspace) -> dict[str, Any]:
    return {
        "records": len(ws.get("records") or []),
        "screened": len(ws.get("screening") or []),
        "cards": len(ws.get("cards") or []),
        "appraised": len(ws.get("appraisals") or []),
        "first_screenings_read_early": len(ws.get("screen_cache") or {}),
    }


def tools(
    literature: Callable[[RunContext], LiteraturePort],
    stopping: Callable[[Workspace], CheckResult],
) -> list[HarnessTool]:
    from logos_hypothesis.evidence.review_round import REVIEW_ROUND

    blocking = _review_round(literature, stopping)

    async def start(ctx: RunContext, args: ReviewRoundArgs) -> dict[str, Any]:
        ws = current_workspace()
        job = _job(ws)
        if job is not None:
            if job["status"] == "running" and not _alive(ws):
                _interrupted(ws)
            if why := blocked(ws, START_ROUND):
                return {"error": why}
        protocol = ws.get("protocol")
        if protocol is None or not protocol.get("locked"):
            return {"error": "lock the protocol before a round"}
        seq = (job or {}).get("seq", 0) + 1
        ws.put(
            JOB,
            {
                "seq": seq,
                "status": "running",
                "read": False,
                "started_at": _now(),
                "serves": list(args.serves),
                **_state_before(ws),
            },
            Actor.code,
        )
        _TASKS[id(ws)] = asyncio.ensure_future(_run(ctx, ws, args, blocking))
        return {
            "started": seq,
            "state": "running",
            "meanwhile": "Draft with propose_hypothesis, write rivals, record dispositions: they "
            "write other objects. Tools that rest on the evidence (select_set, build_map, "
            "write_brief, record_gap_choice, the protocol) wait until the round ends.",
            "next": f"call {AWAIT_ROUND} when your drafts stand; it gives the result and says "
            "which hypotheses the new cards bear on",
        }

    async def wait(ctx: RunContext, args: AwaitArgs) -> dict[str, Any]:
        ws = current_workspace()
        job = _job(ws)
        if job is None:
            return {"error": f"no round was started: {START_ROUND} starts one"}
        if job["status"] == "running":
            if not _alive(ws):
                _interrupted(ws)
            elif not args.wait:
                return {"round": job["seq"], "state": "running", **_progress(ws)}
            else:
                await asyncio.wait({_TASKS[id(ws)]})
        job = _job(ws) or job
        return _report(ws, job)

    return [
        HarnessTool(
            Tool(
                START_ROUND,
                "Start one round of the review (the same round as review_round, with the same "
                "arguments) and go on with your own reasoning while it runs: draft hypotheses and "
                "rivals from what you hold. The round searches the sources side by side, reads "
                "what the quick sources returned while the slow ones are still asked, and screens, "
                "reads and appraises as review_round does. Tools that rest on its evidence wait "
                "until it ends. Use review_round when nothing else waits for it.",
                ReviewRoundArgs,
                start,
                mutates=True,
            ),
            REVIEW_ROUND.name,
        ),
        HarnessTool(
            Tool(
                AWAIT_ROUND,
                "Wait for the round started with start_review_round and read its result: the "
                "counts, the coverage and, for every hypothesis you hold (the ones you drafted "
                "meanwhile too), the new cards on its cell and columns. Judge each hypothesis the "
                "new cards touch (keep, revise, add a rival or send another round) before "
                "select_set. wait false only says how far the round is.",
                AwaitArgs,
                wait,
                memo=False,
            ),
            AWAIT_ACTION.name,
        ),
    ]


def _interrupted(ws: Workspace) -> None:
    """A round whose task is gone (the process stopped): say so and keep what it stored."""
    ws.update(
        JOB,
        lambda job: (
            {
                **(job or {}),
                "status": "interrupted",
                "result": {
                    "error": "the round was interrupted before it ended",
                    "kept": "what it stored stays",
                    "next": "call review_round with no queries to go on from where it stopped",
                },
                "finished_at": _now(),
            }
            if (job or {}).get("status") == "running"
            else job
        ),
        Actor.code,
    )


def _report(ws: Workspace, job: dict[str, Any]) -> dict[str, Any]:
    """The result of a round with what its new evidence touches, judged against the hypotheses as
    they stand now; marks it read."""
    result = dict(job.get("result") or {})
    result["round"] = job["seq"]
    result["state"] = job["status"]
    if job["status"] == "done":
        before = {k: set(v) for k, v in (job.get("before") or {}).items()}
        cards_before = set(job.get("cards_before") or [])
        synthesis = round_synthesis(ws, before, cards_before, list(job.get("serves") or []))
        started = set(job.get("hypotheses_at_start") or [])
        rows = synthesis["hypotheses"]
        result["synthesis"] = synthesis
        result["hypotheses_touched"] = [
            r["id"] for r in rows if r["new_cards_on_its_cell"] or r["new_cards_on_its_columns"]
        ]
        result["hypotheses_drafted_during_the_round"] = [
            r["id"] for r in rows if r["id"] not in started
        ]
        result["next"] = (
            "Judge each hypothesis in hypotheses_touched against its new cards (read them with "
            "read_object, name cards, keys): keep it, revise it with propose_hypothesis, add a "
            "rival, or send another round. A hypothesis drafted during the round was written "
            "without this evidence."
        )
    ws.update(JOB, lambda held: {**(held or {}), "read": True}, Actor.code)
    return result


async def settle(ctx: RunContext, ws: Workspace, cancel: bool) -> None:
    """The end of an agent task: wait for the round beside it, or, when the task was interrupted,
    stop it (its state stays ``running`` and a rerun sees it as interrupted)."""
    task = _TASKS.get(id(ws))
    if task is None:
        return
    if not task.done():
        if cancel:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        else:
            await asyncio.wait({task})
    _TASKS.pop(id(ws), None)


def guarded(found: list[HarnessTool]) -> list[HarnessTool]:
    """``found`` with the refusal of ``blocked`` added to the precheck of each tool it names. Only
    the agent is refused the tools of ``UNTIL_READ`` for an unread result: a call code makes at the
    end of the stage's time goes on, and the unread result is stated as a gap."""

    def wrap(ht: HarnessTool) -> HarnessTool:
        name = ht.tool.name
        if name not in WHILE_RUNNING:
            return ht
        inner = ht.precheck

        def precheck(args: Any) -> str | None:
            why = blocked(current_workspace(), name, calling_actor() is Actor.agent)
            return why or (inner(args) if inner is not None else None)

        return replace(ht, precheck=precheck)

    return [wrap(ht) for ht in found]
