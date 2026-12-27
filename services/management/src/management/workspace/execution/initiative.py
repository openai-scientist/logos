"""What an Execution Workspace does without being asked.

The plan is locked, so most of the way needs nobody's judgement: code starts the runs, reads the
family by its locked rules and moves from phase to phase, and calls the assistant where there is
something to find out. The researcher keeps what is theirs: accepting the family, opening the
sealed rows (once, with a reason), approving a deviation, writing the conclusions.

``go_on`` is called after anything changes (a link accepted, a run ended, a conclusion written, a
turn ended). It reads the record and does what is due, so it can be called twice and after a
restart:

1. the development runs start once the locks and the data version hold;
2. once every run the family needs gave its result, the family is read. A run that failed leaves
   the reading to the researcher: they may correct it and run it again;
3. the assistant is asked, once for each ``due`` moment, to look at what just came in;
4. the independent review reads the assistant's work once its turn on the reading ends, and the
   researcher's conclusions once they are all written. The assistant takes up the first
   review's points, once.

In ``guided`` mode (``agent.mode``) code starts none of it by itself: the phases move, and each
step that is due is held for the researcher (``workspace.ready``, ``ready``) until they say to
go on, which does that one step. Approvals are the researcher's in every
mode."""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from uuid import UUID

from logos_execution.family import no_skill
from sqlalchemy import select

from management.core.errors import APIError
from management.workspace import phases
from management.workspace.configuration import in_use
from management.workspace.execution import service
from management.workspace.models import AgentSession, Workspace
from management.workspace.record import append_record, study_reads, study_writes

logger = logging.getLogger("management.workspace.execution")

#: the first words of a turn the platform asked for
ASKED = "[platform]"
#: a step code would take by itself, held for the researcher in guided mode
#: every step running in this process
tasks: set[asyncio.Task] = set()


@dataclass(frozen=True)
class Moment:
    """Something the assistant has not looked at: ``key``, what it is about (``on``: the moment
    is asked once for each) and what the assistant is told."""

    key: str
    on: str
    text: str


DEVELOPED = (
    "Every design ran on its development rows; the sealed rows are still closed. Look into these "
    "results beside the plan, on the development rows: where the models fail, what drives the "
    "result, which locked assumption the data strain. Choose what is worth knowing for this "
    "question; a few analyses that could change how the result is understood are worth more "
    "than many. Then tell the researcher, shortly, what you found, what it means for the "
    "confirmation, and what opening the sealed rows would and would not settle."
)
READ = (
    "The family was read by its locked rules. Read the result, then do the research that gives "
    "it meaning: carry out the locked analyses that are yours (forks with by: assistant), look "
    "for what could break the conclusion or explain it, and set it beside the papers the "
    "question rests on. Then draft a conclusion for each hypothesis, and tell the researcher, "
    "shortly, what was found, how far it can be trusted and what would settle the rest."
)
REVIEWED = (
    "An independent reviewer read the work. Take up each point below on its merits: check it "
    "with an analysis where one can settle it (name the point in answers), correct the draft "
    "where the point is right (name the points it takes up), and where the reviewer is wrong, "
    "say so in the draft with the evidence. A point you cannot settle stays open and is printed "
    "as a limitation: say which. The points:\n"
)


NO_SKILL = (
    "\n\nFirst of all: for {where}, neither model of a comparison is shown to beat a constant "
    "prediction on these rows (the notes of the results give the numbers). Until that is "
    "explained, the difference between the models answers nothing. Find the cause as the skill "
    "beyond-the-locked-result says under 'When no model beats a constant prediction', then tell "
    "the researcher plainly that the models do not predict here, what the cause is, and that "
    "the choice is theirs: take the design back to Experimental Design, record a deviation, or "
    "go on and report that the question could not be answered on these rows."
)


def _flat(state: service.State) -> str:
    """The addition to a moment when models that do not predict were compared, or nothing."""
    f = state.family
    assert f is not None
    where = [
        f"{f.member(design)['member']} on the {part} rows"
        for (design, part), done in sorted(state.done.items())
        # only a result scored beside the constant prediction can say so
        if (done.get("result") or {}).get("skill")
        and (result := state.result(design, part)) is not None
        and no_skill(result)
    ]
    return NO_SKILL.format(where=", ".join(where)) if where else ""


def _results(state: service.State, part: str) -> bool:
    f = state.family
    assert f is not None
    return all("result" in state.done.get((d, part), {}) for d in f.protocols if part in f.parts(d))


def _forks_in(state: service.State, part: str | None = None) -> bool:
    return all(
        (state.forks.get(key) or {}).get("status") == "done"
        for key in state.forks_needed()
        if part is None or key[1] == part
    )


def readable(state: service.State) -> bool:
    """Whether the platform reads the family now: every run the family needs gave its result."""
    return (
        state.reading is None
        and all("result" in state.done.get(k, {}) for k in state.needed())
        and _forks_in(state)
    )


def due(state: service.State) -> Moment | None:
    """What the assistant has not looked at yet, or None."""
    f = state.family
    if f is None or state.running:
        return None
    found: Moment | None = None
    broken = {
        f"{d} on the {p} rows": b for (d, p), b in sorted(state.done.items()) if "failure" in b
        and "No sandbox" not in b["failure"]  # nothing the assistant can find out
    }  # fmt: skip
    first = next((r for r in state.reviews if r["stage"] == "drafts" and r.get("points")), None)
    if state.reading is not None:
        on = str(state.reading["seq"])
        found = Moment("read", on, READ + _flat(state))
        if first is not None and not state.conclusions:
            points = "\n".join(f"- {p['id']}, on {p['on']}: {p['text']}" for p in first["points"])
            found = Moment("reviewed", on, REVIEWED + points)
    elif broken:
        said = "; ".join(f"{k}: {b['failure']}" for k, b in broken.items())
        found = Moment(
            "failed", ", ".join(broken),
            f"These runs gave no result: {said}. Find the cause. If running again can help, do "
            "it with execution_run; if the plan or the data are the cause, say which and what "
            "to do (a deviation, or a request to the Workspace that can change it).",
        )  # fmt: skip
    elif f.confirms and state.seal is None and _results(state, "development"):
        found = Moment("developed", f.object_id + f":{f.version}", DEVELOPED + _flat(state))
    if found is None or any(a["moment"] == found.key and a["on"] == found.on for a in state.asked):
        return None
    return found


def stage_of(state: service.State) -> str:
    """What a review of the work now reads: the assistant's drafts, or the conclusions."""
    f = state.family
    mine = {m["member"] for m in f.members if m.get("primary", True)} if f else set()
    return "conclusions" if mine and mine <= set(state.conclusions) else "drafts"


def review_due(state: service.State) -> bool:
    """Whether the independent review runs now: once on the drafts, after the assistant's turn on
    the reading, and once on the conclusions."""
    if state.reading is None or state.package is not None:
        return False
    stage = stage_of(state)
    if stage == "drafts" and not any(a["moment"] == "read" for a in state.asked):
        return False
    return not any(r["stage"] == stage and r["seq"] > state.reading["seq"] for r in state.reviews)


# ---- the assistant's turn ----------------------------------------------------------------------


async def _session(app_state, workspace_id: UUID, user_id: UUID) -> AgentSession:
    """The researcher's conversation in this Workspace: the latest, or a new one."""
    async with study_writes(app_state, workspace_id) as db:
        row = await db.scalar(
            select(AgentSession)
            .where(
                AgentSession.workspace_id == workspace_id,
                AgentSession.created_by == user_id,
                AgentSession.role == "assistant",
            )
            .order_by(AgentSession.created_at.desc())
            .limit(1)
        )
        if row is None:
            row = AgentSession(
                workspace_id=workspace_id, role="assistant", status="idle", created_by=user_id,
            )  # fmt: skip
            db.add(row)
            await db.flush()
        return row


async def _ask(app_state, workspace: Workspace, user_id: UUID, moment: Moment, family) -> None:
    from management.workspace.design.assistant import start

    session = await _session(app_state, workspace.id, user_id)
    turn_id = await start(
        app_state, workspace, session, user_id, f"{ASKED} {moment.text}", title="Execution"
    )
    async with study_writes(app_state, workspace.id) as db:
        await append_record(
            db, workspace.id, kind=service.TURN_ASKED, actor_kind="platform",
            actor_user_id=user_id,
            payload={"family": family.ref, "moment": moment.key, "on": moment.on,
                     "turn_id": turn_id, "session_id": str(session.id),
                     "summary": f"Asked the assistant to look at: {moment.key}."},
        )  # fmt: skip


async def _turn(app_state, workspace_id: UUID) -> bool:
    """Whether the assistant is in a turn in this Workspace, or waits for the researcher: the
    end of the turn goes on from there (``WorkspaceKind.turn_ended``)."""
    from management.workspace.turns import turns_of

    async with study_reads(app_state, workspace_id) as db:
        rows = list(
            await db.scalars(
                select(AgentSession).where(
                    AgentSession.workspace_id == workspace_id, AgentSession.role == "assistant"
                )
            )
        )
    return any(turns_of(app_state).busy(x.id) or x.status == "waiting_approval" for x in rows)


# ---- the steps ---------------------------------------------------------------------------------


async def _state(app_state, workspace_id: UUID) -> tuple[Workspace, service.State, bool | None]:
    from management.workspace.execution.agent import data_readable

    async with study_reads(app_state, workspace_id) as db:
        workspace = await db.get(Workspace, workspace_id)
        state = await service.state_of(db, workspace)
        return workspace, state, await data_readable(db, state)


async def _held(app_state, workspace: Workspace, key: str, text: str) -> None:
    """Say once what code would do now, and do nothing: the researcher says when (``ready``)."""
    from management.workspace import ready

    await ready.hold(app_state, workspace.id, f"execution:{key}", text)


async def take_step(app_state, workspace_id: UUID, user_id: UUID, _argument: str) -> None:
    """The researcher's go-on for a step held in guided mode: take the step that is due."""
    go_on(app_state, workspace_id, user_id, asked=True)


async def _step(app_state, workspace_id: UUID, user_id: UUID, *, asked: bool = False) -> None:
    """Do the step that is due. ``asked``: the researcher said to go on, so a step held in guided
    mode is taken."""
    from management.workspace.execution import critic

    workspace, state, data = await _state(app_state, workspace_id)
    f = state.family
    if f is None:
        return
    await phases.advance(app_state, workspace)
    if service.progress(state).broken_locks or data is False:
        return
    async with study_reads(app_state, workspace_id) as db:
        guided = (await in_use(db, workspace))["agent.mode"] == "guided"
    held = guided and not asked
    for part in ("development", "sealed") if state.seal is not None else ("development",):
        waits = [
            d for d, p in state.needed()
            if p == part and (d, p) not in state.done and (d, p) not in state.running
        ]  # fmt: skip
        if waits and held:
            return await _held(
                app_state, workspace, f"runs:{part}:{','.join(waits)}",
                f"start the {part} runs of {', '.join(waits)}.",
            )  # fmt: skip
        if waits:
            await service.start_runs(
                app_state, workspace, part, waits, user_id=user_id, by_code=True
            )
            return
    if readable(state) and held:
        return await _held(
            app_state, workspace, "read", "read the family by its locked rules: every result is in."
        )
    if readable(state):
        await service.read_results(app_state, workspace, user_id=user_id, by_code=True)
        await phases.advance(app_state, workspace)
        workspace, state, _ = await _state(app_state, workspace_id)
        held = guided  # the researcher's go-on took this step, not the next
    if await _turn(app_state, workspace_id):
        return
    moment = due(state)
    if moment is not None and held:
        return await _held(
            app_state, workspace, f"ask:{moment.key}:{moment.on}",
            f"ask the assistant to look at what came in ({moment.key}).",
        )  # fmt: skip
    if moment is not None:
        try:
            await _ask(app_state, workspace, user_id, moment, f)
        except APIError as error:
            # no model, the budget spent, or the researcher asked first: the work stands without
            logger.info("the assistant was not asked (%s): %s", moment.key, error.code)
            if guided:
                return  # the go-on was for this step: the next waits for the researcher
        else:
            return
    if review_due(state) and held:
        return await _held(
            app_state, workspace, f"review:{stage_of(state)}",
            f"start the independent review of the {stage_of(state)}.",
        )  # fmt: skip
    if review_due(state):
        try:
            await critic.review(app_state, workspace, user_id=user_id)
        except APIError as error:
            logger.info("the review did not run: %s", error.code)
        else:
            go_on(app_state, workspace_id, user_id)


_running: dict[UUID, asyncio.Task] = {}
_again: dict[UUID, UUID] = {}
_asked: set[UUID] = set()


def go_on(app_state, workspace_id: UUID, user_id: UUID, *, asked: bool = False) -> None:
    """Do what is due in the Workspace, in the background, one step at a time: called while a
    step runs, it runs once more after it. ``asked``: the researcher said to go on, so the step
    held for them in guided mode is taken (only that one)."""
    if workspace_id in _running:
        _again[workspace_id] = user_id
        if asked:
            _asked.add(workspace_id)
        return
    if asked:
        _asked.add(workspace_id)

    async def steps() -> None:
        by: UUID | None = user_id
        try:
            while by is not None:
                try:
                    taken = workspace_id in _asked
                    _asked.discard(workspace_id)
                    await _step(app_state, workspace_id, by, asked=taken)
                except Exception:  # noqa: BLE001 - the Workspace still goes on by hand
                    logger.warning("execution did not go on by itself", exc_info=True)
                by = _again.pop(workspace_id, None)
        finally:
            _running.pop(workspace_id, None)

    task = _running[workspace_id] = asyncio.create_task(steps())
    tasks.add(task)
    task.add_done_callback(tasks.discard)


async def quiet(app_state, workspace_id: UUID) -> None:
    """Until the step running for the Workspace ends (a review it started, above all)."""
    task = _running.get(workspace_id)
    if task is not None:
        await asyncio.gather(task, return_exceptions=True)
