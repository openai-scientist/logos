"""What an Execution Workspace does without being asked.

The plan is locked, so most of the way needs nobody's judgement: code starts the runs, reads the
family by its locked rules and moves from phase to phase, and calls the assistant where there is
something to find out. The researcher keeps what is theirs: accepting the family, opening the
sealed rows (once, with a reason), approving a deviation, writing the conclusions.

``go_on`` is called after anything changes (a link accepted, a run ended, a conclusion written, a
turn ended). It reads the record and does what is due, so it can be called twice and after a
restart:

1. the development runs start once the locks and the data version hold;
2. once every run the family needs ended, the family is read. A run that failed is first looked
   into by the assistant, once, who may run it again; then what did end is read;
3. the assistant is asked, once for each ``due`` moment, to look at what just came in;
4. the independent review reads the assistant's work once its turn on the reading ends, and the
   researcher's conclusions once they are all written. The assistant takes up the first
   review's points, once.

Approvals are the researcher's."""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from uuid import UUID

from logos_execution.forks import apart
from sqlalchemy import select

from management.core.errors import APIError
from management.workspace import phases
from management.workspace.execution import service
from management.workspace.models import AgentSession, StudyRecord, Workspace
from management.workspace.record import append_record, study_reads, study_writes
from management.workspace.waiting import Stand

logger = logging.getLogger("management.workspace.execution")

#: the first words of a turn the platform asked for
ASKED = "[platform]"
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
    "confirmation, and what opening the sealed rows would and would not settle. Say too that "
    "nothing is confirmed while they stay closed, that they may stop at this first answer, and "
    "what you advise."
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
    "say so in the draft with the evidence. The sentences of the package are written by code "
    "from the results, save the words of execution_write_report: a point on them alone is "
    "answered by saying so. A point you cannot settle "
    "stays open and is printed "
    "as a limitation: say which. Then write the researcher the message they will act on, whole in "
    "itself, as if they had read nothing before: the answer to their question first, with the "
    "number, its interval and the rows it comes from; what it means for their decision; the one "
    "or two doubts that could change it; what to do next. They never saw the review: do not tell "
    "it, and name no point or run by its number. The points:\n"
)


def _results(state: service.State, part: str) -> bool:
    f = state.family
    assert f is not None
    return all("result" in state.done.get((d, part), {}) for d in f.protocols if part in f.parts(d))


def _forks_in(state: service.State) -> bool:
    return all((state.forks.get(key) or {}).get("status") == "done" for key in state.forks_needed())


def _broken(state: service.State) -> dict[str, str]:
    """The runs that gave no result, for a reason the assistant can look into, with it."""
    return {
        f"{d} on the {p} rows": b["failure"] for (d, p), b in sorted(state.done.items())
        if "failure" in b and "No sandbox" not in b["failure"]
    }  # fmt: skip


def readable(state: service.State) -> bool:
    """Whether the platform reads the family now: every run the family needs ended, and the
    assistant has looked once into those that gave no result."""
    ended = [state.done.get(k) for k in state.needed()]
    if state.reading is not None or not all(ended) or not _forks_in(state):
        return False
    failed, broken = sum("failure" in b for b in ended), _broken(state)
    on = ", ".join(broken)
    return not failed or (
        failed == len(broken)
        and any(a["moment"] == "failed" and a["on"] == on for a in state.asked)
    )


def _disagreements(state: service.State) -> str:
    """What the numbers just read contradict, for the assistant to look into first."""
    rows = [r for r in state.reading.get("readings", []) if r.get("decision")]
    first = {(r["design"], r["item"]): r["decision"]["interval"] for r in rows
             if r["part"] == "development"}  # fmt: skip
    found = [f"{r['key']}: another locked analysis gives {x}" for r in rows
             for x in r.get("fragile") or []]  # fmt: skip
    for r in rows:
        was = first.get((r["design"], r["item"]))
        if r["part"] == "sealed" and was and apart(r["decision"]["interval"], was):
            found.append(f"{r['key']}: its interval does not meet that of the first look")
    for (d, part), body in sorted(state.done.items()):
        if (second := body.get("recount") or {}).get("state") == "mismatch":
            found.append(f"{d} on the {part} rows: a second computation found {second.get('why')}")
    if not found:
        return ""
    return (
        "\n\nThese do not agree. Look for the reason first, in any way you see fit, and tell the "
        "researcher what it is, or that you did not find it. A reason explains the result; the "
        "level stays as read, since only a corrected and repeated run could raise it:\n"
        + "\n".join(f"- {x}" for x in found)
    )


def due(state: service.State) -> Moment | None:
    """What the assistant has not looked at yet, or None."""
    f = state.family
    if f is None or state.running:
        return None
    found: Moment | None = None
    broken = _broken(state)
    first = next((r for r in state.reviews if r["stage"] == "drafts" and r.get("points")), None)
    if state.reading is not None:
        on = str(state.reading["seq"])
        found = Moment("read", on, READ + _disagreements(state))
        if first is not None and not state.conclusions:
            points = "\n".join(f"- {p['id']}, on {p['on']}: {p['text']}" for p in first["points"])
            found = Moment("reviewed", on, REVIEWED + points)
    elif broken:
        said = "; ".join(f"{k}: {why}" for k, why in broken.items())
        found = Moment(
            "failed", ", ".join(broken),
            f"These runs gave no result: {said}. Find the cause. If running again can help, do "
            "it with execution_run; if the plan or the data are the cause, say which and what "
            "to do (a deviation, or a request to the Workspace that can change it). If nothing "
            "helps, tell the researcher plainly: the study still ends, with what did run and the "
            "reason the rest gave no number.",
        )  # fmt: skip
    elif f.confirms and state.seal is None and _results(state, "development"):
        found = Moment("developed", f.object_id + f":{f.version}", DEVELOPED)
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
                     "summary": "Asked the assistant to go on with what just happened."},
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


async def _stopped(app_state, workspace_id: UUID) -> bool:
    """Whether a person stopped the assistant's last turn and has done nothing here since: what
    code does goes on, no turn of a model starts."""
    async with study_reads(app_state, workspace_id) as db:
        last = await db.scalar(
            select(StudyRecord)
            .where(StudyRecord.workspace_id == workspace_id, StudyRecord.kind == "turn.finished",
                   StudyRecord.payload["role"].as_string() == "assistant")
            .order_by(StudyRecord.seq.desc()).limit(1)
        )  # fmt: skip
        if last is None or last.payload.get("status") != "cancelled":
            return False
        since = await db.scalar(
            select(StudyRecord.seq)
            .where(StudyRecord.workspace_id == workspace_id, StudyRecord.seq > last.seq,
                   StudyRecord.actor_kind == "user").limit(1)
        )  # fmt: skip
    return since is None


# ---- the steps ---------------------------------------------------------------------------------


async def _state(app_state, workspace_id: UUID) -> tuple[Workspace, service.State, bool | None]:
    from management.workspace.execution.agent import data_readable

    async with study_reads(app_state, workspace_id) as db:
        workspace = await db.get(Workspace, workspace_id)
        state = await service.state_of(db, workspace)
        return workspace, state, await data_readable(db, state)


async def _step(app_state, workspace_id: UUID, user_id: UUID) -> None:
    """Do the step that is due."""
    from management.workspace.execution import critic

    workspace, state, data = await _state(app_state, workspace_id)
    f = state.family
    if f is None:
        return
    await phases.advance(app_state, workspace)
    if service.progress(state).broken_locks or data is False:
        return
    for part in ("development", "sealed") if state.seal is not None else ("development",):
        waits = [
            d for d, p in state.needed()
            if p == part and (d, p) not in state.done and (d, p) not in state.running
        ]  # fmt: skip
        waits += [
            d for d, p, fork in state.forks_needed()
            if p == part and d not in waits
            and (state.forks.get((d, p, fork)) or {}).get("status") == "interrupted"
        ]  # fmt: skip
        if waits:
            await service.start_runs(
                app_state, workspace, part, waits, user_id=user_id, by_code=True
            )
            return
    failed = any("failure" in b for b in state.done.values())
    # a run that failed may still be put right in the turn that looks into it
    if readable(state) and not (failed and await _turn(app_state, workspace_id)):
        await service.read_results(app_state, workspace, user_id=user_id, by_code=True)
        await phases.advance(app_state, workspace)
        workspace, state, _ = await _state(app_state, workspace_id)
    if await _turn(app_state, workspace_id) or await _stopped(app_state, workspace_id):
        return
    moment = due(state)
    if moment is not None:
        try:
            await _ask(app_state, workspace, user_id, moment, f)
        except APIError as error:
            # no model, the budget spent, or the researcher asked first: the work stands without
            logger.info("the assistant was not asked (%s): %s", moment.key, error.code)
        else:
            return
    if review_due(state):
        try:
            await critic.review(app_state, workspace, user_id=user_id)
        except APIError as error:
            logger.info("the review did not run: %s", error.code)
        else:
            go_on(app_state, workspace_id, user_id)


_running: dict[UUID, asyncio.Task] = {}
_again: dict[UUID, UUID] = {}


def go_on(app_state, workspace_id: UUID, user_id: UUID) -> None:
    """Do what is due in the Workspace, in the background, one step at a time: called while a
    step runs, it runs once more after it."""
    if workspace_id in _running:
        _again[workspace_id] = user_id
        return

    async def steps() -> None:
        by: UUID | None = user_id
        try:
            while by is not None:
                try:
                    await _step(app_state, workspace_id, by)
                except Exception:  # noqa: BLE001 - the Workspace still goes on by hand
                    logger.warning("execution did not go on by itself", exc_info=True)
                by = _again.pop(workspace_id, None)
        finally:
            _running.pop(workspace_id, None)

    task = _running[workspace_id] = asyncio.create_task(steps())
    tasks.add(task)
    task.add_done_callback(tasks.discard)


async def restarted(app_state, workspace: Workspace, rows: list[StudyRecord]) -> None:
    """The server stopped under runs of the locked plan: they start again by themselves."""
    go_on(app_state, workspace.id, rows[-1].actor_user_id)


async def quiet(app_state, workspace_id: UUID) -> None:
    """Until the step running for the Workspace ends (a review it started, above all)."""
    task = _running.get(workspace_id)
    if task is not None:
        await asyncio.gather(task, return_exceptions=True)


# ---- who it waits for --------------------------------------------------------------------------


async def stands(app_state, db, workspace: Workspace) -> Stand | None:
    """What only Execution knows of who is waited for; None: the conversation says."""
    return standing(await service.state_of(db, workspace), workspace.id in _running)


def _chance(family: service.Family) -> str:
    """What the plan said the final check can show, where that is little: said before the rows
    are opened, as they are opened once."""
    found = [
        (p.diagnosis.power_at_sesoi, p.strategy.rows_used if p.strategy else None)
        for p in family.protocols.values()
        if p.level == "confirmation" and p.diagnosis is not None
        and p.diagnosis.adequate is False and p.diagnosis.power_at_sesoi is not None
    ]  # fmt: skip
    if not found:
        return ""
    power, rows = min(found, key=lambda x: x[0])
    few = f"its {rows:,} rows" if rows else "its rows"
    return (
        f". That check may settle nothing: {few} have a chance of about {power:.0%} of seeing the "
        "smallest difference that matters. A final check that does not settle it would not mean "
        "there is no difference"
    )


def standing(state: service.State, working: bool) -> Stand | None:
    if state.family is None:
        return Stand(
            "you", "hand a locked plan on from Experimental Design and accept it here",
            next="its runs start by themselves", answer=[{"by": "screen", "part": "inputs"}],
        )  # fmt: skip
    if state.package is not None:
        return Stand("nobody", "Nothing is waited for: the research package is ready")
    if state.running:
        count = len(state.running)
        return Stand(
            "me", f"{count} run{'s' if count > 1 else ''} of the locked plan",
            next="I read what they gave",
            since=min((x["since"] for x in state.running.values() if x.get("since")), default=None),
            why="each method is fitted on every split of the rows, as the plan says",
        )  # fmt: skip
    if working:
        return Stand("me", "The next step of the locked plan", next="I tell you what it gave")
    if due(state) is not None or review_due(state):
        return None  # the assistant or the reviewer is about to be called
    if state.reading is not None:
        part = "package" if stage_of(state) == "conclusions" else "conclusions"
        return Stand(
            "you",
            "read the result, then ask for the package" if part == "package"
            else "read the result and write what you conclude, in your own words",
            next="the research package is assembled",
            answer=[{"by": "screen", "part": part}],
        )  # fmt: skip
    if state.family.confirms and state.seal is None and _results(state, "development"):
        return Stand(
            "you", "open the rows kept aside for the final check, or stop at this first answer"
            + _chance(state.family),
            next="the final check runs once and is read by the rule fixed before",
            answer=[{"by": "screen", "part": "seal"}],
        )  # fmt: skip
    return None
