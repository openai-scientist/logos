"""The phases of every Workspace: a service of the platform.

A kind declares its phases (``WorkspaceKind.plan``, a ``PhasePlan``) and how its record reads
against them (``WorkspaceKind.phases``: a reading of its record with the state of each exit
condition, and the way to write what a move appends). The platform does the rest, the same way
for every kind: the progress, the preview of a move, the move itself (written on the kind's
record, refused when the record moved on since it was read, or forward before the phase's
minimum holds), the text the agent reads before each model call with the tools of other phases
it refuses, and the agent's ``propose_phase_change``. A kind may let code move it forward
(``PhaseAccess.forward``): as soon as the current phase's minimum holds, before the agent's next
model call, unless the study was moved back into that phase. Otherwise the agent moves forward at
once when every exit condition holds (the researcher is told and may move back); a move back, or
one that leaves a condition open, waits for the researcher.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from typing import Any
from uuid import UUID

from logos_agent import PhaseNow, Refused, Result, ToolSpec, tool
from logos_data.objects import PhaseEntered
from logos_data.phase_plan import PhasePlan, Row
from pydantic import BaseModel

from management.workspace import kinds
from management.workspace.models import Workspace
from management.workspace.record import Actor, RecordMoved, study_reads


@dataclass
class PhaseAccess:
    """How the platform reaches a kind's record for its phases. ``run(work, write=...)`` runs
    ``work(record, rows)`` on the kind's record read against its phases (``rows``: the state of
    each exit condition and the work left) and, with ``write``, persists what ``work`` appended.
    ``moved(record, summary, entered)``: what the kind adds to its record on a move (the data
    Workspace: a limitation for each condition carried). ``note()``: what follows the phase text
    for the agent. ``forward``: code moves to the next phase once the current one's minimum
    holds, so the agent spends no call proposing it."""

    run: Callable[..., Awaitable[Any]]
    moved: Callable[[Any, Any, Any], None] | None = None
    note: Callable[[], Awaitable[str]] | None = None
    forward: bool = False


def _result(data: dict[str, Any], refs: Any = ()) -> Result:
    """A phase tool's result: phase keys and the plan's own words, never a row of the data, so
    every string is an allowed word."""
    words = [w for v in data.values() for w in ([v] if isinstance(v, str) else v)
             if isinstance(w, str)]  # fmt: skip
    return Result(data, refs=refs, words=[*data, *words])


class NoPhases(LookupError):
    """The Workspace's kind declares no phases."""


def _declared(workspace: Workspace) -> tuple[PhasePlan, Callable[..., PhaseAccess]]:
    kind = kinds.kind_of(workspace.kind)
    if kind.plan is None or kind.phases is None:
        raise NoPhases(f"a {workspace.kind} Workspace has no phases")
    return kind.plan, kind.phases


def _progress(plan: PhasePlan, record: Any, rows: Mapping[str, Row]) -> list[dict[str, Any]]:
    return plan.progress(rows, plan.current(record))


async def progress(app_state, workspace: Workspace, actor: Actor) -> dict[str, Any]:
    """Every phase with its value, outputs, exit conditions and state; the current phase, the
    summaries of the moves and the limitations they carried."""
    plan, access = _declared(workspace)

    def work(record, rows):
        return {
            "phases": _progress(plan, record, rows),
            "current": plan.current(record),
            "summaries": [s.model_dump(mode="json") for s in plan.summaries(record)],
            "limitations": plan.carried(record),
        }

    return await access(app_state, workspace, actor).run(work, write=False)


async def preview(
    app_state,
    workspace: Workspace,
    actor: Actor,
    to: str,
    reasons: dict[str, str] | None = None,
) -> dict[str, Any]:
    """What moving to ``to`` would record, written nowhere."""
    plan, access = _declared(workspace)
    return await access(app_state, workspace, actor).run(
        lambda record, rows: plan.change(
            _progress(plan, record, rows), to, reasons, plan.added(record)
        ),
        write=False,
    )


async def move(
    app_state,
    workspace: Workspace,
    actor: Actor,
    to: str,
    *,
    by: str,
    summary: str,
    reason: str | None = None,
    reasons: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Move to ``to`` with a summary of the phase left (``PhasePlan.move``), written on the
    kind's record; a record that moved on since it was read refuses it (``RecordMoved``).
    ``reasons``: why each minimum condition left open cannot be met, where the plan allows it."""
    plan, access = _declared(workspace)
    reached = access(app_state, workspace, actor)

    def work(record, rows):
        done, entered = plan.move(
            record, _progress(plan, record, rows), to, by=by, summary=summary, reason=reason,
            reasons=reasons,
        )  # fmt: skip
        if reached.moved is not None:
            reached.moved(record, done, entered)
        return {"from": done.phase, "phase": entered.phase, "carried": done.carried,
                "entered": entered.id}  # fmt: skip

    moved = await reached.run(work, write=True)
    # what the kind starts once a phase is entered, after the move is written, whoever moved
    started = kinds.kind_of(workspace.kind).entered
    if started is not None and actor.user_id is not None:
        started(app_state, workspace.id, actor.user_id, moved["phase"])
    return moved


def reader(app_state, workspace_id: UUID, actor: Actor) -> Callable[[], Awaitable[PhaseNow]]:
    """The current phase for the agent's instructions, read before each model call."""

    async def now() -> PhaseNow:
        async with study_reads(app_state, workspace_id) as db:
            workspace = await db.get(Workspace, workspace_id)
        plan, access = _declared(workspace)
        reached = access(app_state, workspace, actor)
        moved = await _forward(app_state, workspace, actor, plan, reached)

        def work(record, rows):
            left = plan.summaries(record)
            text = plan.now_text(_progress(plan, record, rows), left[-1].open if left else ())
            return plan.current(record), text

        key, text = await reached.run(work, write=False)
        note = await reached.note() if reached.note is not None else ""
        if moved is not None:
            text = FORWARDED.format(**{**moved, "carried": len(moved["carried"])}) + "\n\n" + text
        return PhaseNow(key, text + (f"\n\n{note}" if note else ""), plan.tools_refused(key))

    return now


#: Who moves a phase forward when code does it, and what the agent is told after.
FORWARD_BY = "code: the phase's minimum holds"
FORWARDED = (
    "Code moved the study from {from} to {phase}: the minimum of {from} holds, and the "
    "{carried} conditions still open there are carried to the handoff as limitations. Go on "
    "here; go back (propose_phase_change with a reason) only for work there that would change "
    "the result."
)


async def _forward(
    app_state, workspace: Workspace, actor: Actor, plan: PhasePlan, reached: PhaseAccess
) -> dict[str, Any] | None:
    """Move to the next phase that applies when the kind lets code do it and the current phase's
    minimum holds, unless the study was moved back into it (the agent went back for work there,
    and moves on itself); the move, or None."""
    if not reached.forward:
        return None

    def next_phase(record, rows) -> str | None:
        progress = _progress(plan, record, rows)
        now = next(p for p in progress if p["current"])
        entered = [e for e in record.items(PhaseEntered) if e.plan == plan.name]
        came = entered[-1].from_phase if entered else None
        if not now["ready"] or (came in plan.keys and plan.keys.index(came) > now["phase"]):
            return None
        return next((p["key"] for p in progress[now["phase"] + 1 :]
                     if p["state"] != "not_applicable"), None)  # fmt: skip

    to = await reached.run(next_phase, write=False)
    if to is None:
        return None
    try:
        return await move(app_state, workspace, actor, to, by=FORWARD_BY,
                          summary="Code moved on: the minimum of the phase holds.")  # fmt: skip
    except (ValueError, RecordMoved):
        return None


#: What the model is told in auto mode when it ends a turn before the plan's last phase.
GO_ON = (
    "Auto mode: the researcher handed you the whole walk and the study is in {phase}, before the "
    "last phase. Do not end the turn: go on with the next open item of this phase (your "
    "instructions list them) or propose the next phase. End it only to wait for the researcher."
)


def going_on(mode: str | None, phase, last: str):
    """The settle hook of a phased kind in auto mode: before ``last``, the model is told to go on
    (``GO_ON``); None otherwise."""

    async def check() -> str | None:
        if mode != "auto":
            return None
        now = await phase()
        return None if now is None or now.key == last else GO_ON.format(phase=now.key)

    return check


class OpenReason(BaseModel):
    """Why a minimum condition is left open on a move forward: its ``key`` and ``why``."""

    key: str
    why: str


def _reasons(given: list[OpenReason] | None) -> dict[str, str] | None:
    return {r.key: r.why for r in given} if given else None


def toolkit(context) -> list[ToolSpec]:
    """``propose_phase_change``, for the agent of every kind that has phases."""
    actor = Actor("agent", context.user_id, f"{context.role}:{context.model}")

    async def workspace() -> Workspace:
        async with study_reads(context.app_state, context.workspace_id) as db:
            return await db.get(Workspace, context.workspace_id)

    async def phase_preview(
        to: str, summary: str = "", reason: str = "", open_reasons: list[OpenReason] | None = None
    ) -> Result:
        """What the approval card shows: the phase left and entered, the direction, the exit
        conditions not met and what the move carries to the handoff, with the agent's reason
        for each minimum condition it leaves open."""
        try:
            plan = await preview(
                context.app_state, await workspace(), actor, to, _reasons(open_reasons)
            )
        except ValueError as error:
            raise Refused(str(error)) from error
        return _result(
            {"from": plan["from"], "to": plan["to"],
             "direction": "back" if plan["back"] else "forward", "open": plan["open"],
             "carried": plan["carried"]}
        )  # fmt: skip

    async def approved_by_researcher(arguments) -> bool:
        """Whether the move needs the researcher: back, or forward with a condition left open.
        A move forward that leaves nothing open is the agent's, done at once and told."""
        given = arguments.get("open_reasons") or []
        try:
            plan = await preview(
                context.app_state, await workspace(), actor, str(arguments.get("to")),
                _reasons([OpenReason.model_validate(r) for r in given]),
            )  # fmt: skip
        except ValueError:
            return True
        return bool(plan["back"] or plan["open"] or plan["carried"])

    async def refused_move(arguments) -> str | None:
        """Why moving to ``to`` would be refused (a minimum open with no reason, a phase
        skipped): the call then runs at once and is refused, with no approval asked for a move
        that cannot happen."""
        given = arguments.get("open_reasons") or []
        try:
            await preview(
                context.app_state, await workspace(), actor, str(arguments.get("to")),
                _reasons([OpenReason.model_validate(r) for r in given]),
            )  # fmt: skip
        except ValueError as error:
            return str(error)
        return None

    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=True,
        title="Move to phase {to}",
        preview=phase_preview,
        refuses=refused_move,
        waits=approved_by_researcher,
    )
    async def propose_phase_change(
        to: str, summary: str, reason: str = "", open_reasons: list[OpenReason] | None = None
    ) -> Result:
        """Propose moving the Workspace to the next phase (``to``: a phase key from your phase
        text) once the current phase's minimum holds, with a plain summary of what this phase
        made and what stays open; or back to an earlier phase, with ``reason``. The phases are
        done in order: a move forward past the next phase is refused, and so is one with a
        minimum condition open, unless your phase text says a condition you cannot meet may be
        left open: then give ``open_reasons``, one per such condition: its ``key`` and ``why``
        (what was tried and what is missing). The researcher approves every change; each
        condition not met is carried to the handoff as a limitation. A move forward with every
        exit condition met is made at once, and the researcher is told; a move back or one that
        leaves a condition open waits for their approval."""
        arguments = {"to": to, "open_reasons": [r.model_dump() for r in open_reasons or []]}
        if await approved_by_researcher(arguments):
            who = f"{context.user_id} (proposed by agent:{context.role})"
        else:
            who = f"agent:{context.role}"
        try:
            moved = await move(
                context.app_state, await workspace(), actor, to, by=who, summary=summary,
                reason=reason or None, reasons=_reasons(open_reasons),
            )  # fmt: skip
        except (ValueError, RecordMoved) as error:
            raise Refused(str(error)) from error
        return _result({"phase": moved["phase"], "carried": moved["carried"]})

    return [propose_phase_change]
