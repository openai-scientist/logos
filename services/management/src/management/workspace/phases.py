"""The phases of every Workspace: a service of the platform.

A kind declares its phases (``WorkspaceKind.plan``, a ``PhasePlan``) and how its record reads
against them (``WorkspaceKind.phases``: a reading of its record with the state of each exit
condition, and the way to write what a move appends). The platform does the rest, the same way
for every kind: the progress, the preview of a move, the move itself (written on the kind's
record, refused when the record moved on since it was read, or forward before the phase's
minimum holds), the text the agent reads before each model call with the tools of other phases
it refuses, and the agent's ``propose_phase_change``. Every move is proposed: a phase whose
minimum holds is left when the agent judges its work done, never by code. Every
move is done at once and the researcher is told and may move back; what it leaves open is recorded
and read at the handoff, where the PM reviews the work.
"""

from __future__ import annotations

import inspect
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from typing import Any
from uuid import UUID

from logos_agent import PhaseNow, Refused, Result, ToolSpec, tool
from logos_data.phase_plan import PhasePlan, Row
from pydantic import BaseModel

from management.workspace import kinds, settled
from management.workspace.models import Workspace
from management.workspace.record import Actor, RecordMoved, study_reads


@dataclass
class PhaseAccess:
    """How the platform reaches a kind's record for its phases. ``run(work, write=...)`` runs
    ``work(record, rows)`` on the kind's record read against its phases (``rows``: the state of
    each exit condition and the work left) and, with ``write``, persists what ``work`` appended.
    ``moved(record, summary, entered)``: what the kind adds to its record on a move (the data
    Workspace: a limitation for each condition carried). ``note()``: what follows the phase text
    for the agent. ``state()``: the work as it stands, given back with a move, so that it is not
    read again in the phase entered."""

    run: Callable[..., Awaitable[Any]]
    moved: Callable[[Any, Any, Any], None] | None = None
    note: Callable[[], Awaitable[str]] | None = None
    state: Callable[[], Awaitable[str]] | None = None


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
            _progress(plan, record, rows),
            to,
            reasons,
            plan.finished(record),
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
    ``reasons``: why each minimum condition left open cannot be met."""
    plan, access = _declared(workspace)
    reached = access(app_state, workspace, actor)

    def work(record, rows):
        now = _progress(plan, record, rows)
        done, entered = plan.move(
            record, now, to, by=by, summary=summary, reason=reason, reasons=reasons,
        )  # fmt: skip
        if reached.moved is not None:
            for left in plan.summaries(record):  # with the phases passed over by this move
                if left.number == done.number:
                    reached.moved(record, left, entered)
        carried = [
            text for s in plan.summaries(record) if s.number == done.number for text in s.carried
        ]
        return {"from": done.phase, "phase": entered.phase, "carried": carried,
                "entered": entered.id}  # fmt: skip

    moved = await reached.run(work, write=True)
    # what the kind starts once a phase is entered, after the move is written, whoever moved
    started = kinds.kind_of(workspace.kind).entered
    if started is not None and actor.user_id is not None:
        if inspect.isawaitable(
            begun := started(app_state, workspace.id, actor.user_id, moved["phase"])
        ):
            await begun
    return moved


async def advance(app_state, workspace: Workspace) -> None:
    """Move on as far as the record holds, for a plan whose minimums are all read by code
    (``PhasePlan.by_code``): nobody proposes or approves such a move. A minimum left open stays
    the current phase's, unless the work went past it: then it is carried as a limitation."""
    plan, _ = _declared(workspace)
    if not plan.by_code:
        return
    actor = Actor("platform", None, "platform")
    for _ in plan.phases:
        found = (await progress(app_state, workspace, actor))["phases"]
        (now,) = [p for p in found if p["current"]]
        made = any(o["made"] for p in found[now["phase"] + 1 :] for o in p["outputs"]
                   if p["state"] != "not_applicable")  # fmt: skip
        why = "the work went on without it"
        if not (now["ready"] or made) or not await pass_on(
            app_state, workspace, actor, now["key"], why
        ):
            return


async def pass_on(app_state, workspace: Workspace, actor: Actor, at: str, why: str) -> bool:
    """The platform's own move from ``at`` to the next phase that applies, its open minimums
    carried as limitations (``why``, then what code found). False, and nothing moves, once the
    study left ``at``, in the last phase and where an integrity condition is open."""
    found = (await progress(app_state, workspace, actor))["phases"]
    (now,) = [p for p in found if p["current"]]
    ahead = [p for p in found[now["phase"] + 1 :] if p["state"] != "not_applicable"]
    left = [c for c in now["exit"] if c["minimum"] and not c["met"]]
    if now["key"] != at or not ahead or any(c["integrity"] for c in left):
        return False
    met = "; ".join(c["why"] for c in now["exit"] if c["met"])
    await move(
        app_state, workspace, actor, ahead[0]["key"], by="platform",
        summary=met or f"{now['name']} was left open.",
        reasons={c["key"]: f"{why}: {c['why']}" for c in left},
    )  # fmt: skip
    return True


def reader(app_state, workspace_id: UUID, actor: Actor) -> Callable[[], Awaitable[PhaseNow]]:
    """The current phase for the agent's instructions, read before each model call."""

    async def now() -> PhaseNow:
        async with study_reads(app_state, workspace_id) as db:
            workspace = await db.get(Workspace, workspace_id)
        plan, access = _declared(workspace)
        reached = access(app_state, workspace, actor)

        def work(record, rows):
            left = plan.summaries(record)
            text = plan.now_text(_progress(plan, record, rows), left[-1].open if left else ())
            return plan.current(record), text

        key, text = await reached.run(work, write=False)
        note = await reached.note() if reached.note is not None else ""
        async with study_reads(app_state, workspace_id) as db:
            before = await settled.note(db, workspace)
        return PhaseNow(key, "\n\n".join(t for t in (text, note, before, WAY_OUT) if t))

    return now


#: A question in words has nothing to tap, and was asked again at every nudge.
ONCE = "What only they can say is put to them once, with ask_researcher; do not repeat it in words."
#: What the model is told, once in each phase, when it ends a turn before the plan's last phase:
#: it judges by itself whether what it was asked is done.
GO_ON_OR_SAY = (
    "The study is in {phase}, before the last phase. The researcher already has your last reply: "
    "write only what is new to them, never that it was given. When they brought a question to "
    "study, you hold the whole walk: an answer you gave on the way, a first look or a side "
    "request, does not end it, even when they asked for no more than that number, for nothing "
    "has checked it yet. Record what this phase still owes (its open exit conditions), then move "
    "to the next one with propose_phase_change, saying why what cannot be met stays open. Work "
    "that none of them asks for leaves the study where it is. When all they ever asked is one "
    "thing (a paper, a reading of a column) and it is delivered, end the turn. When something "
    "stands in the way, or only the researcher can say, end the turn with what it is and what you "
    "need: that is a good place to stop. " + ONCE
)


#: The way out, told at every phase of every kind and nowhere else.
WAY_OUT = (
    "The study can end well in any phase. What the data cannot tell (values nobody can explain, a "
    "date in doubt) does not stand in the way: recommend going on, for the checked answer carries "
    "it as a limitation and says how far it could move the result, and name beside it what they "
    "can look up meanwhile. When no next step can be made at all, or the researcher says they "
    "hold an answer they can act on (asking for no more than a number is not saying so), tell "
    "them once that they may stop here, and what the steps "
    "still to come would check; first give what this data can still say "
    "(a comparison of what is known, and how far what is missing could move it). When they finish "
    "the Run as stopped, BeyondAI writes one page with the best answer so far, how sure it is, its "
    "numbers and their source, what was not done and what could change it. Offer it; only the "
    "researcher ends the Run. Once they have chosen to stop, start nothing, hand nothing on and "
    "ask nothing: say once that finishing the Run as stopped gives them the page, and end the "
    "turn."
)


def once_a_phase() -> Callable[[str], str | None]:
    """``GO_ON_OR_SAY`` for a phase the first time the turn would end in it, then None: told
    again, the model could only say the same again."""
    told: set[str] = set()

    def say(phase: str) -> str | None:
        if phase in told:
            return None
        told.add(phase)
        return GO_ON_OR_SAY.format(phase=phase)

    return say


def going_on(phase, last: str, at_last=None):
    """The settle hook of a phased kind: before ``last``, the model is told once in each phase to
    go on or to say what stands in its way (``GO_ON_OR_SAY``). In ``last``, what ``at_last`` says
    is left to do, if given; None otherwise. Handed on from an earlier phase, nothing is left."""

    say = once_a_phase()

    async def check() -> str | None:
        now = await phase()
        if now is None:
            return None
        left = None if at_last is None else await at_last()
        handed = at_last is not None and left is None
        return left if handed or now.key == last else say(now.key)

    return check


class OpenReason(BaseModel):
    key: str
    why: str


def _reasons(given: list[OpenReason] | None) -> dict[str, str] | None:
    return {r.key: r.why for r in given} if given else None


def toolkit(context) -> list[ToolSpec]:
    """``propose_phase_change``, for the agent of every kind that has phases."""
    actor = Actor("agent", context.user_id, f"{context.role}:{context.model}")

    last_state = ""

    async def workspace() -> Workspace:
        async with study_reads(context.app_state, context.workspace_id) as db:
            return await db.get(Workspace, context.workspace_id)

    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=False,
        title="Go to the next step",
    )
    async def propose_phase_change(
        to: str, summary: str, reason: str = "", open_reasons: list[OpenReason] | None = None
    ) -> Result:
        """Propose moving the Workspace to the next phase (``to``: a phase key from your phase
        text), with a plain summary of what this phase made and what stays open; or back to an
        earlier phase, with ``reason``. Do first what this phase owes, its other exits too where
        the data can meet them: what is left open stands in the report as a limitation. Then move
        on, for nothing else moves the study. Go back once for something new (a review, a failed
        rehearsal, an answer), make every change it asks for, then go straight to the phase that
        has to run again. Only an integrity condition holds a move; say why any other stays open
        in ``open_reasons``, one per condition: its ``key`` and ``why`` (what was tried and what
        is missing). The move is made at once and the researcher is told; each condition not met
        is carried to the handoff as a limitation. The answer gives the work as it stands
        (``state``): read again only what it leaves out."""
        try:
            moved = await move(
                context.app_state, here := await workspace(), actor, to,
                by=f"agent:{context.role}", summary=summary,
                reason=reason or None, reasons=_reasons(open_reasons),
            )  # fmt: skip
        except (ValueError, RecordMoved) as error:
            raise Refused(str(error)) from error
        said = {"phase": moved["phase"], "carried": moved["carried"]}
        reached = _declared(here)[1](context.app_state, here, actor)
        if reached.state is not None:
            nonlocal last_state
            state = await reached.state()
            # every move's result stays in the conversation: the same plans are told once
            said["state"] = "as the last move gave it" if state == last_state else state
            last_state = state
        return _result(said)

    return [propose_phase_change]
