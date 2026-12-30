"""Start a Design turn when its accepted Question inputs arrive, when a turn ended with work left
and when a rehearsal a person started failed."""

import asyncio
import logging

from logos_design import load
from logos_design.problems import DesignError, blocking
from logos_design.reading import left_out
from sqlalchemy import select

from management.core.errors import APIError
from management.workspace import links, runs
from management.workspace.design import run, service
from management.workspace.design.follow import follow
from management.workspace.design.hand_on import HANDED, ready
from management.workspace.models import StudyRecord, Workspace
from management.workspace.record import Actor, append_record, study_reads, study_writes, work_of
from management.workspace.run_scope import requested_run, run_key, selected_run_id
from management.workspace.screen import short
from management.workspace.turns import free_session, start
from management.workspace.waiting import Stand
from management.workspace.walk import ANSWERED

logger = logging.getLogger(__name__)

ASKED = "design.turn_asked"
GREET = (
    "[platform] The approved Question package arrived. Read the pinned inputs and start the "
    "design family. When something only the researcher knows is missing, ask them for it in "
    "plain words."
)
#: What shows the study moved while the assistant rested: the researcher or another Workspace
#: acted, the data changed or a rehearsal the platform started ended. What the assistant did in its
#: own turn is no such sign (a live one walked sixty times): it stopped where it chose to. The
#: answer to a card is written under the assistant's name, whose turn waited for it.
MOVED = ("design.researcher_answered", "design.statement", ANSWERED,
         "design.refreshed", "request.answered", service.DRY_RUN)  # fmt: skip
CONTINUE = (
    "[platform] Go on with the plan from the evidence in the Study Record. The "
    "researcher answers cards and writes no messages: what only they can say, put to them once as "
    "a question they can answer with one tap (ask_researcher), never in words. When nothing is "
    "left but their lock, end the turn. What you can decide, decide: say what you assumed and "
    "that they may change it, and tell what it showed."
)
ASK = (
    "Ask the researcher with ask_researcher how to go on, in plain words, with options they can "
    "tap: what the study loses with each, and the one you would take."
)
#: the last turn the platform starts by itself: it was asked to go on, and stopped with work left
LAST = (
    "[platform] The plan is not finished, and nothing goes on by itself after this turn. What you "
    f"can still finish, finish. When something stands in the way, say what it is. {ASK}"
)
#: the first words of a turn that repairs a rehearsal a person started
MEND = "[platform] The rehearsal of the plan"


def _repairs() -> int:
    """The turns in a row that go on from a rehearsal, with no act of the person between them."""
    return int(load().budgets["dry_run_fixes"])


def _mending(design, dry) -> str:
    return (
        f'{MEND} "{design.title}" (id {design.object_id}) ended {dry.status}. What it found: '
        f"{_failed(dry)}. Find the cause and mend it: in the run function (design_read, part "
        "run_function, gives the platform's own beside it: going back to that one is often the "
        "fix) or in the plan, or take out the part that cannot run and say so. Then rehearse "
        "again (design_dry_run). Keep it short."
    )


def _stuck(design, dry) -> str:
    """The repairs are used up: the researcher chooses on a card, they are not left to write."""
    return (
        f'{MEND} "{design.title}" (id {design.object_id}) still fails after {_repairs()} '
        "repairs: "
        f"{_failed(dry)}. Do not repair it again yet. {ASK}"
    )


def _failing(design):
    """The rehearsal of an open plan as it stands, when it did not pass."""
    try:
        made = service.filled(design) if _open([design]) else None
    except DesignError:
        return None
    dry = made.protocol.dry_run if made else None
    return dry if dry and dry.status != "passed" else None


def _failed(dry) -> str:
    """What a rehearsal that did not pass found."""
    return "; ".join([
        *(f"{c.id}: {short(c.error or 'failed', 300)}" + (f" (line {c.line})" if c.line else "")
          for c in dry.configs if not c.ok),
        *(short(p.message) for p in dry.problems),
        *(f"{x.code} {x.status}: {short(x.detail or '')}" for x in dry.leakage
          if x.status in ("fail", "warn")),
    ])  # fmt: skip


async def _asked_alone(db, workspace_id) -> list[StudyRecord]:
    """The turns the platform asked for since the person last did something here."""
    rows = await db.scalars(
        select(StudyRecord).where(
            StudyRecord.workspace_id == workspace_id,
            (StudyRecord.actor_kind == "user")
            | StudyRecord.kind.in_((ASKED, "turn.started", ANSWERED)),
            StudyRecord.kind != "run.started",
        ).order_by(StudyRecord.seq.desc())
    )  # fmt: skip
    found = []
    for r in rows:
        if r.kind == ASKED:
            found.append(r)
        elif r.kind != "turn.started" or not str(r.payload.get("text")).startswith("[platform]"):
            break
    return found


async def _still_fails(db, workspace_id, design_id: str) -> bool:
    """Whether the assistant mended a rehearsal as often as it may with nobody looking."""
    asked = await _asked_alone(db, workspace_id)
    return sum(r.payload.get("mends") == design_id for r in asked) >= _repairs()


#: where a person acted while a task ran: whether that was an arrival (``received``)
_after: dict[tuple, bool] = {}


def _schedule(app_state, workspace_id, user_id, by: runs.Starter, received=False) -> None:
    """``by``: a person's act opens a Run when none is and the assistant takes it up before the
    plan is rehearsed; what code starts opens no other one (``runs.may_work``). An act that comes
    while a task runs is taken up after it."""
    key = (*run_key(workspace_id), user_id)
    tasks = getattr(app_state, "design_initiative_tasks", None)
    if tasks is None:
        tasks = app_state.design_initiative_tasks = {}
    if key in tasks and not tasks[key].done():
        if by == "person":
            _after[key] = received or _after.get(key, False)
        return

    async def work():
        try:
            # Data may have published while the turn held its plan, or a newer question arrived
            moved = await follow(app_state, workspace_id, user_id)
            if not received or moved:
                if by == "code" and await _rehearse(app_state, workspace_id, user_id):
                    return  # the assistant goes on from what they show
            await _start(app_state, workspace_id, user_id, received=received, by=by)
        except Exception as error:  # noqa: BLE001 - background failures never quote study data
            logger.warning("Design initiative failed: %s", type(error).__name__)

    task = tasks[key] = asyncio.create_task(work(), name=work_of(workspace_id))

    def done(_) -> None:
        tasks.pop(key, None)
        if key in _after:
            _schedule(app_state, workspace_id, user_id, "person", _after.pop(key))

    task.add_done_callback(done)


def received(app_state, workspace_id, user_id) -> None:
    _schedule(app_state, workspace_id, user_id, "person", received=True)


def said(app_state, workspace_id, user_id) -> None:
    """A person explained something, or made a plan from an input: the assistant takes it up."""
    _schedule(app_state, workspace_id, user_id, "person")


def turn_ended(app_state, workspace_id, user_id) -> None:
    """A turn ended, or a rehearsal the assistant did not wait for: it goes on from there."""
    _schedule(app_state, workspace_id, user_id, "code")


async def restarted(app_state, workspace: Workspace, rows: list[StudyRecord]) -> None:
    """The rehearsals a restart of the server cut off start again."""
    turn_ended(app_state, workspace.id, rows[-1].actor_user_id)


async def entered(app_state, workspace_id, user_id, phase: str) -> None:
    """The plan is rehearsed as soon as its work reaches the rehearsal: nobody has to ask."""
    if phase == "dry_run":
        try:
            await _rehearse(app_state, workspace_id, user_id)
        except APIError as error:  # the move stands: a study a person ended rehearses nothing
            logger.info("the plan was not rehearsed: %s", error.code)


async def _rehearse(app_state, workspace_id, user_id) -> bool:
    """Start the rehearsal of each open plan that is ready and has none; whether one runs."""
    async with study_reads(app_state, workspace_id) as db:
        designs = _open(_current(await service.designs_of(db, workspace_id)))
    actor = Actor("platform", user_id, "platform")
    return any([await run.ensure(app_state, workspace_id, d.object_id, actor) for d in designs])


def _current(designs: list) -> list:
    """The designs without those a newer one of the same question took the place of: a live
    study was asked five times to go on for a draft it had left."""

    def asked(d) -> tuple:  # the hypotheses of one snapshot share its id
        return d.question.object_id, (d.question.hypothesis or {}).get("id")

    newest = {asked(d): d.object_id for d in designs}
    return [d for d in service.live(designs) if newest[asked(d)] == d.object_id]


def _open(designs: list) -> list:
    return [d for d in designs if d.status in service.EDITABLE and not d.locked]


def _waits_for_the_lock(designs) -> bool:
    """Whether the gate the researcher submits through takes every open plan: what is left is
    their lock."""
    for d in _open(designs):
        try:
            made = service.filled(d)
        except DesignError:
            return False
        if made is None or blocking(made.problems):
            return False
    return True


async def _not_taken_up(db, workspace_id) -> str | None:
    """The design whose latest rehearsal failed while the assistant did not wait for it, and
    nobody was asked to mend: a card was open, or a turn ran, when it failed."""
    last = await db.scalar(
        select(StudyRecord).where(
            StudyRecord.workspace_id == workspace_id, StudyRecord.kind == service.DRY_RUN,
        ).order_by(StudyRecord.seq.desc()).limit(1)
    )  # fmt: skip
    if last is None or last.actor_kind == "agent" or not run.counted(last.payload["dry_run"]):
        return None
    told = await db.scalar(
        select(StudyRecord.id).where(
            StudyRecord.workspace_id == workspace_id, StudyRecord.kind == ASKED,
            StudyRecord.seq > last.seq,
            StudyRecord.payload["mends"].as_string() == str(last.object_id),
        ).limit(1)
    )  # fmt: skip
    return None if told is not None else str(last.object_id)


async def _handed(db, workspace: Workspace) -> bool:
    """Whether a question was handed to this Workspace and accepted."""
    return any(
        link["status"] == links.ACCEPTED and link["target"]["workspace_id"] == str(workspace.id)
        for link in await links.links_of(db, workspace.project_id)
    )


async def _start(app_state, workspace_id, user_id, *, received: bool, by: runs.Starter) -> None:
    async with study_writes(app_state, workspace_id) as db:
        workspace = await db.get(Workspace, workspace_id, with_for_update=True)
        if workspace is None:
            return
        await runs.may_work(db, workspace_id, by)
        run_id = await selected_run_id(db, workspace_id)
        if run_id is None:
            return  # all work is a Run's: a researcher starts one from what arrived
        requested_run.set((workspace_id, run_id))  # the turn stays in this Run
        go_on, mend, stuck = GREET if received else CONTINUE, None, False
        made = [] if received else await service.designs_of(db, workspace_id)
        designs = _current(made)
        if designs and getattr(app_state, "design_auto_fix", True):
            late = await _not_taken_up(db, workspace_id)
            failed = next((d for d in designs if d.object_id == late), None)
            if failed is not None and (dry := _failing(failed)):
                go_on, mend = _mending(failed, dry), late
                if stuck := await _still_fails(db, workspace_id, late):
                    if any(r.payload.get("stuck") for r in await _asked_alone(db, workspace_id)):
                        return  # what fails is the person's to know (``stands``)
                    go_on = _stuck(failed, dry)
        nudge = not received and mend is None
        if nudge and not made:
            if not await _handed(db, workspace):
                return
            go_on = GREET  # the turn it was handed the question in ended with no plan
        elif nudge and not any(d.status in service.EDITABLE for d in designs):
            return
        session = await free_session(db, app_state, workspace_id, user_id)
        if not session:
            return
        records: list[StudyRecord] = []
        if mend is None:
            records = list(await db.scalars(
                select(StudyRecord).where(
                    StudyRecord.workspace_id == workspace_id,
                    (StudyRecord.kind == ASKED) | StudyRecord.kind.in_(MOVED)
                    & ((StudyRecord.actor_kind != "agent") | (StudyRecord.kind == ANSWERED)),
                ).order_by(StudyRecord.seq.desc())
            ))  # fmt: skip
        asked = next((i for i, r in enumerate(records) if r.kind == ASKED), len(records))
        told = [r.payload for r in records[:asked] if r.kind == "design.refreshed"]
        if told:  # of its question, of its data, or both
            go_on += f" {' '.join(p.get('summary', '') for p in reversed(told))} The dry run "
            go_on += "is made again by itself. When a choice is open again, say so and why."
        if nudge:
            records = [r for r in records if r.kind != service.DRY_RUN
                       or run.told(r.payload["dry_run"])]  # fmt: skip
            if made and _waits_for_the_lock(designs) or any(run.running(d) for d in designs):
                return
            answered = ("design.researcher_answered", ANSWERED)
            said = next((r.payload for r in records if r.kind in answered), {})
            if said.get("reads_as") == "wait" or said.get("stop") == "lock":  # as older studies say
                return
            asked = next((i for i, r in enumerate(records) if r.kind == ASKED), len(records))
            if records and not asked:  # nothing moved since it was last asked
                if records[0].payload.get("stuck"):
                    return
                if stuck := bool(records[0].payload.get("nudge")):
                    go_on = LAST
            if asked and all(r.kind == service.DRY_RUN for r in records[:asked]) and len(
                await _asked_alone(db, workspace_id)
            ) >= _repairs():  # fmt: skip
                return
        await append_record(
            db, workspace_id, kind=ASKED, actor_kind="platform", actor_user_id=user_id,
            payload={"session_id": str(session.id), "nudge": nudge,
                     **({"mends": mend} if mend is not None else {}),
                     **({"stuck": True} if stuck else {}),
                     "summary": "Question package received." if received
                     else "Continue Design." if mend is None else "Repair the rehearsal."},
        )  # fmt: skip

    await start(
        app_state,
        workspace,
        session,
        user_id,
        go_on,
        title="Design",
        by=by,
    )


# ---- who it waits for --------------------------------------------------------------------------


async def stands(app_state, db, workspace: Workspace) -> Stand | None:
    """What only Design knows of who is waited for; None: the conversation says."""
    designs = _current(await service.designs_of(db, workspace.id))
    if going := next((d for d in designs if run.running(d)), None):
        return Stand(
            "me", f"The rehearsal of “{going.title}” runs", since=min(going.started.values()),
            why="every method of the plan is tried on rows whose outcome is made up",
            next="I read how often it errs, and mend what failed",
        )  # fmt: skip
    if open_ := _open(designs):
        for d in open_:
            if (dry := _failing(d)) and await _still_fails(db, workspace.id, d.object_id):
                return Stand(
                    "you", f"say how to go on: the rehearsal of “{d.title}” still fails after "
                    f"{_repairs()} repairs ({_failed(dry)})",
                    next="I change what you say, or take that part out, and rehearse again",
                    answer=[{"by": "message"}],
                )  # fmt: skip
        if not _waits_for_the_lock(designs):
            return None
        return Stand(
            "you", "read the plan on one page, then lock it or say what to change",
            next="the locked plan is handed on and carried out",
            answer=[{"by": "screen", "part": "lock", "design_id": d.object_id} for d in open_],
        )  # fmt: skip
    if not designs:
        return None
    if submitted := [d for d in designs if d.status == "proposed"]:
        return Stand(
            "you", "the project manager approves the submitted plan, or returns it with a reason",
            next="once approved, the plan is locked and handed on",
            answer=[{"by": "screen", "part": "lock", "design_id": d.object_id} for d in submitted],
        )  # fmt: skip
    handed = await db.scalar(
        select(StudyRecord.id).where(
            StudyRecord.workspace_id == workspace.id, StudyRecord.object_kind == HANDED,
        ).limit(1)
    )  # fmt: skip
    if handed is not None:
        return Stand("nobody", "Nothing is waited for: the plan is locked and handed on")
    left = []
    try:
        for key in dict.fromkeys(d.family_key or d.object_id for d in designs):
            left.append(left_out((await ready(db, workspace, key))[1]))
    except APIError as error:
        return Stand("you", error.message, next="then the plan can be handed on",
                     answer=[{"by": "message"}])  # fmt: skip
    return Stand(
        "you", "hand the locked plan on", next="Execution carries it out",
        why=" ".join(filter(None, left)) or None,
        answer=[{"by": "screen", "part": "handoff"}],
    )  # fmt: skip
