"""Start a Design turn when its accepted Question inputs arrive, when a turn ended with work left
and when a rehearsal a person started failed."""

import asyncio
import logging

from logos_agent.runtime import SETTLE_NUDGES
from logos_design.lifecycle import submit_problems
from logos_design.problems import DesignError
from logos_design.standard import standard_of
from sqlalchemy import select

from management.workspace.design import run, service
from management.workspace.design.follow import follow
from management.workspace.design.hand_on import HANDED
from management.workspace.models import StudyRecord, Workspace
from management.workspace.record import append_record, study_writes
from management.workspace.screen import short
from management.workspace.turns import free_session, start
from management.workspace.waiting import Stand

logger = logging.getLogger(__name__)

ASKED = "design.turn_asked"
GREET = (
    "[platform] The approved Question package arrived. Read the pinned inputs and start the "
    "design family. When something only the researcher knows is missing, ask them for it in "
    "plain words."
)
#: What shows the study moved: the researcher acted, the plan was stated or its data changed. The
#: assistant's own walk between phases is no such sign: a live one walked sixty times.
MOVED = ("design.researcher_answered", "design.statement", "approval.decided",
         "design.refreshed")  # fmt: skip
CONTINUE = (
    "[platform] Go on with the plan from the evidence in the Study Record. When something stands "
    "in the way, or the next step is the researcher's, end the turn and say what it is. When your "
    "last words asked the researcher something only they can say, put it to them once as a "
    "question they can answer with one tap (ask_researcher), never in words again. What you can "
    "decide, decide: say what you assumed and that they may change it, and tell what it showed."
)
#: added only when the plan moved since the assistant was last asked to go on
CORRECTED = " The plan now reads a corrected table: make its trial runs again on it."
#: the first words of a turn that repairs a rehearsal a person started
MEND = "[platform] The rehearsal the researcher started of the plan"


def mending(design) -> str | None:
    """What the assistant is asked when that rehearsal failed; None when no try is left or the
    plan moved since."""
    if design is None or not _open([design]) or (made := service.filled(design)) is None:
        return None
    dry = made.protocol.dry_run
    failed = len(run.failures(design, made.protocol))
    allowed = 1 + int(standard_of(made.protocol).budgets["dry_run_fixes"])
    if dry is None or dry.status == "passed" or failed >= allowed:
        return None
    found = [
        *(f"{c.id}: {short(c.error or 'failed', 300)}" + (f" (line {c.line})" if c.line else "")
          for c in dry.configs if not c.ok),
        *(short(p.message) for p in dry.problems),
        *(f"{x.code} {x.status}: {short(x.detail or '')}" for x in dry.leakage
          if x.status in ("fail", "warn")),
    ]  # fmt: skip
    return (
        f'{MEND} "{design.title}" (id {design.object_id}) ended {dry.status} (try {failed} of '
        f"{allowed}). What it found: {'; '.join(found[:12])}. Find the cause. If it is in the run "
        "function, read it (design_read_run_function gives the platform's own beside it: going "
        "back to that one is often the fix), write the fix (design_write_run_function), rehearse "
        "again (design_dry_run) and wait for it (design_dry_run_wait), while tries are left. If "
        "the cause is in the plan, change nothing: tell the researcher what to change and where. "
        "Then end the turn. Keep it short."
    )


def _schedule(app_state, workspace_id, user_id, *, received: bool, mend: str | None = None) -> None:
    key = (workspace_id, user_id)
    tasks = getattr(app_state, "design_initiative_tasks", None)
    if tasks is None:
        tasks = app_state.design_initiative_tasks = {}
    if key in tasks and not tasks[key].done():
        return

    async def work():
        try:
            if not received:  # Data may have published while the turn held its plan
                await follow(app_state, workspace_id, user_id)
            await _start(app_state, workspace_id, user_id, received=received, mend=mend)
        except Exception as error:  # noqa: BLE001 - background failures never quote study data
            logger.warning("Design initiative failed: %s", type(error).__name__)

    task = tasks[key] = asyncio.create_task(work())
    task.add_done_callback(lambda _: tasks.pop(key, None))


def received(app_state, workspace_id, user_id) -> None:
    _schedule(app_state, workspace_id, user_id, received=True)


def turn_ended(app_state, workspace_id, user_id) -> None:
    _schedule(app_state, workspace_id, user_id, received=False)


def rehearsal_failed(app_state, workspace_id, user_id, design_id: str) -> None:
    _schedule(app_state, workspace_id, user_id, received=False, mend=design_id)


def _current(designs: list) -> list:
    """The designs without those a newer one of the same question took the place of: a live
    study was asked five times to go on for a draft it had left."""
    newest = {d.question.object_id: d.object_id for d in designs}
    return [d for d in service.live(designs) if newest[d.question.object_id] == d.object_id]


def _open(designs: list) -> list:
    return [d for d in designs if d.status in service.EDITABLE and d.status != service.LOCKED]


def _waits_for_the_lock(designs) -> bool:
    """Whether the gate the researcher submits through takes every open plan as it stands: what
    is left is their lock."""
    for d in _open(designs):
        try:
            made = service.filled(d)
        except DesignError:
            return False
        if made is None or submit_problems(made.protocol, made.problems):
            return False
    return True


async def _not_taken_up(db, workspace_id) -> str | None:
    """The design whose latest rehearsal a person started and nobody was asked to mend: a card was
    open, or a turn ran, when it failed."""
    last = await db.scalar(
        select(StudyRecord).where(
            StudyRecord.workspace_id == workspace_id, StudyRecord.kind == service.DRY_RUN,
        ).order_by(StudyRecord.seq.desc()).limit(1)
    )  # fmt: skip
    if last is None or last.actor_kind != "user" or not run.counted(last.payload["dry_run"]):
        return None
    told = await db.scalar(
        select(StudyRecord.id).where(
            StudyRecord.workspace_id == workspace_id, StudyRecord.kind == ASKED,
            StudyRecord.seq > last.seq,
            StudyRecord.payload["mends"].as_string() == str(last.object_id),
        ).limit(1)
    )  # fmt: skip
    return None if told is not None else str(last.object_id)


async def _start(app_state, workspace_id, user_id, *, received: bool, mend: str | None) -> None:
    async with study_writes(app_state, workspace_id) as db:
        workspace = await db.get(Workspace, workspace_id, with_for_update=True)
        if workspace is None:
            return
        go_on = GREET if received else CONTINUE
        if mend is not None:
            go_on = mending(await service.design_of(db, workspace_id, mend))
        elif not received and getattr(app_state, "design_auto_fix", True):
            late = await _not_taken_up(db, workspace_id)
            if late and (text := mending(await service.design_of(db, workspace_id, late))):
                go_on, mend = text, late
        nudge = not received and mend is None
        designs = _current(await service.designs_of(db, workspace_id)) if nudge else []
        if nudge and not any(d.status in service.EDITABLE for d in designs):
            return
        session = go_on and await free_session(db, app_state, workspace_id, user_id)
        if not session:
            return
        if nudge:
            records = list(await db.scalars(
                select(StudyRecord).where(
                    StudyRecord.workspace_id == workspace_id,
                    StudyRecord.kind.in_((ASKED, *MOVED)),
                ).order_by(StudyRecord.seq.desc())
            ))  # fmt: skip
            if _waits_for_the_lock(designs):
                return
            said = next((r.payload for r in records
                         if r.kind not in ("design.statement", ASKED)), {})  # fmt: skip
            if said.get("reads_as") == "wait" or said.get("stop") == "lock":  # as older studies say
                return
            # nudges in a row with nothing moved: the assistant has no more to do by itself
            since = next((i for i, r in enumerate(records) if r.kind in MOVED), len(records))
            if sum(r.payload.get("nudge", False) for r in records[:since]) >= SETTLE_NUDGES:
                return
            asked_for = await db.scalar(
                select(StudyRecord.payload["text"].as_string()).where(
                    StudyRecord.workspace_id == workspace_id, StudyRecord.kind == "turn.started",
                    StudyRecord.payload["session_id"].as_string() == str(session.id),
                ).order_by(StudyRecord.seq.desc()).limit(1)
            )  # fmt: skip
            if since and (asked_for or "").startswith(MEND):
                return  # the person rehearses by hand: what is left is theirs
            asked = next((i for i, r in enumerate(records) if r.kind == ASKED), len(records))
            if any(r.kind == "design.refreshed" for r in records[:asked]):
                go_on += CORRECTED
        await append_record(
            db, workspace_id, kind=ASKED, actor_kind="platform", actor_user_id=user_id,
            payload={"session_id": str(session.id), "nudge": nudge,
                     **({"mends": mend} if mend is not None else {}),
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
    return Stand(
        "you", "hand the locked plan on", next="Execution carries it out",
        answer=[{"by": "screen", "part": "handoff"}],
    )  # fmt: skip
