"""Start a Design turn when its accepted Question inputs arrive."""

import asyncio
import logging

from logos_agent import Role
from logos_agent.runtime import SETTLE_NUDGES
from logos_design.critique import PROMISE
from logos_design.problems import DesignError
from sqlalchemy import select

from management.workspace.design import assistant, decision, run, service
from management.workspace.design.follow import follow
from management.workspace.design.hand_on import HANDED
from management.workspace.models import AgentSession, StudyRecord, Workspace
from management.workspace.record import append_record, study_writes
from management.workspace.waiting import Stand, asks_in_words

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
    "last words only asked leave for work that is yours, do it now and tell what it showed."
)
#: in place of it when the last words asked something: a live study was asked one thing four times
#: in 84 seconds, each time in words with nothing to tap
ON_A_CARD = (
    "[platform] Your last words asked the researcher something. If only they can say, put it to "
    "them once as a question they can answer with one tap (ask_researcher). If you can decide it, "
    "decide, say what you assumed and that they may change it, and go on. Do not ask it in words "
    "again."
)
#: added only when the plan moved since the assistant was last asked to go on
CORRECTED = " The plan now reads a corrected table: make its trial runs again on it."


def _schedule(app_state, workspace_id, user_id, *, received: bool) -> None:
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
            await _start(app_state, workspace_id, user_id, received=received)
        except Exception as error:  # noqa: BLE001 - background failures never quote study data
            logger.warning("Design initiative failed: %s", type(error).__name__)

    task = tasks[key] = asyncio.create_task(work())
    task.add_done_callback(lambda _: tasks.pop(key, None))


def received(app_state, workspace_id, user_id) -> None:
    _schedule(app_state, workspace_id, user_id, received=True)


def turn_ended(app_state, workspace_id, user_id) -> None:
    _schedule(app_state, workspace_id, user_id, received=False)


def _current(designs: list) -> list:
    """The designs without those a newer one of the same question took the place of: a live
    study was asked five times to go on for a draft it had left."""
    newest = {d.question.object_id: d.object_id for d in designs}
    return [d for d in service.live(designs) if newest[d.question.object_id] == d.object_id]


async def _waits_for_the_lock(db, workspace_id, designs) -> bool:
    """Whether every open plan was reviewed, has its statement (the assistant's, or the
    researcher's own) and did not change since: what is left is the researcher's lock."""
    last, reviewed = {}, set()
    for kind, actor, design, body in await db.execute(
        select(
            StudyRecord.kind, StudyRecord.actor_kind, StudyRecord.object_id, StudyRecord.payload
        ).where(
            StudyRecord.workspace_id == workspace_id,
            StudyRecord.kind.in_(
                ("design.statement", "design.decided", "design.refreshed", service.DRY_RUN,
                 service.CRITIQUE)
            ),
        ).order_by(StudyRecord.seq)
    ):  # fmt: skip
        if kind == service.DRY_RUN and body["dry_run"]["status"] == "passed":
            continue  # the plan as it stands, run and found good: nothing new to do
        last[design] = (kind, actor)
        if kind == service.CRITIQUE:
            reviewed.add(design)
    left = [d for d in designs if d.status in service.EDITABLE]
    return all(
        last.get(d.object_id) == ("design.statement", "agent")
        or last.get(d.object_id) == ("design.statement", "user")
        and d.object_id in reviewed
        for d in left
    )


async def _start(app_state, workspace_id, user_id, *, received: bool) -> None:
    async with study_writes(app_state, workspace_id) as db:
        workspace = await db.get(Workspace, workspace_id, with_for_update=True)
        if workspace is None:
            return
        sessions = list(await db.scalars(
            select(AgentSession).where(
                AgentSession.workspace_id == workspace_id, AgentSession.role == Role.ASSISTANT,
                AgentSession.design_id.is_(None),
            ).order_by(AgentSession.created_at.desc())
        ))  # fmt: skip
        if any(session.status != "idle" for session in sessions):
            return
        session = next((s for s in sessions if s.created_by == user_id), None)
        go_on = CONTINUE
        if not received:
            if session is None:
                return
            designs = _current(await service.designs_of(db, workspace_id))
            if not any(d.status in service.EDITABLE for d in designs):
                return
            records = list(await db.scalars(
                select(StudyRecord).where(
                    StudyRecord.workspace_id == workspace_id,
                    StudyRecord.kind.in_((ASKED, *MOVED)),
                ).order_by(StudyRecord.seq.desc())
            ))  # fmt: skip
            if await _waits_for_the_lock(db, workspace_id, designs):
                return
            answers = [
                r
                for r in records
                if r.kind in (ASKED, "design.researcher_answered", "design.refreshed")
            ]
            if answers and answers[0].payload.get("stop") == "lock":
                return
            # nudges in a row with nothing moved: the assistant has no more to do by itself
            since = next((i for i, r in enumerate(records) if r.kind in MOVED), len(records))
            if sum(r.payload.get("nudge", False) for r in records[:since]) >= SETTLE_NUDGES:
                return
            last = await db.scalar(
                select(StudyRecord).where(
                    StudyRecord.workspace_id == workspace_id, StudyRecord.kind == "message.done",
                    StudyRecord.payload["session_id"].as_string() == str(session.id),
                ).order_by(StudyRecord.seq.desc()).limit(1)
            )  # fmt: skip
            on_a_card = last is not None and asks_in_words(last.payload.get("text"))
            if on_a_card:
                if any(r.payload.get("on_a_card") for r in records[:since]):
                    return  # told once: the question stands, and the next word is theirs
                go_on = ON_A_CARD
            asked = next((i for i, r in enumerate(records) if r.kind == ASKED), len(records))
            if any(r.kind == "design.refreshed" for r in records[:asked]):
                go_on += CORRECTED
        if session is None:
            session = AgentSession(
                workspace_id=workspace_id, role=Role.ASSISTANT, status="idle", created_by=user_id,
            )  # fmt: skip
            db.add(session)
            await db.flush()
        await append_record(
            db, workspace_id, kind=ASKED, actor_kind="platform", actor_user_id=user_id,
            payload={"session_id": str(session.id), "nudge": not received,
                     **({"on_a_card": True} if go_on.startswith(ON_A_CARD) else {}),
                     "summary": "Question package received." if received else "Continue Design."},
        )  # fmt: skip
    await assistant.start(
        app_state,
        workspace,
        session,
        user_id,
        GREET if received else go_on,
        title="Design",
    )


# ---- who it waits for --------------------------------------------------------------------------


def on_change(designs: list) -> Stand | None:
    """A change of the question the assistant argued for and nobody accepted: it waits for the
    researcher, on the plan's page when no card holds it."""
    for d in designs:
        draft = d.drafts.get(PROMISE)
        if draft is None or d.status not in service.EDITABLE:
            continue
        try:
            made = service.filled(d)
        except DesignError:
            continue
        critique = None if made is None else made.protocol.critique
        item = next((i for i in critique.items if i.id == PROMISE), None) if critique else None
        if item is None or item.resolution == "limit":
            continue
        card = decision.card(d, d, draft["text"])
        return Stand(
            "you", card["title"][0].lower() + card["title"][1:], since=draft["at"],
            next="the plan is made ready to lock", meanwhile=True,
            answer=[{"by": "screen", "part": "critique", "design_id": d.object_id,
                     "item_id": PROMISE, "card": card}],
        )  # fmt: skip
    return None


async def stands(app_state, db, workspace: Workspace) -> Stand | None:
    """What only Design knows of who is waited for; None: the conversation says."""
    designs = _current(await service.designs_of(db, workspace.id))
    if found := on_change(designs):
        return found
    if going := next((d for d in designs if run.running(d)), None):
        return Stand(
            "me", f"The rehearsal of “{going.title}” runs", since=min(going.started.values()),
            why="every method of the plan is tried on rows whose outcome is made up",
            next="I read how often it errs, and mend what failed",
        )  # fmt: skip
    open_ = [d for d in designs if d.status in service.EDITABLE and d.status != service.LOCKED]
    if open_:
        if not await _waits_for_the_lock(db, workspace.id, designs):
            return None
        return Stand(
            "you", "read the plan on one page, then lock it or say what to change",
            next="the locked plan is handed on and carried out",
            answer=[{"by": "screen", "part": "lock", "design_id": d.object_id} for d in open_],
        )  # fmt: skip
    if not designs:
        return None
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
