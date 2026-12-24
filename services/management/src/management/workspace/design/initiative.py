"""Start a Design turn when its accepted Question inputs arrive, in the open Run."""

import asyncio
import logging

from logos_agent import Role
from logos_agent.runtime import SETTLE_NUDGES
from sqlalchemy import select

from management.workspace.design import assistant, service
from management.workspace.design.follow import follow
from management.workspace.models import AgentSession, StudyRecord, Workspace
from management.workspace.record import append_record, study_writes
from management.workspace.run_scope import requested_run, selected_run_id
from management.workspace.session_scope import current_sessions

logger = logging.getLogger(__name__)

ASKED = "design.turn_asked"
GREET = (
    "[platform] The approved Question package arrived. Read the pinned inputs and start the "
    "design family. When something only the researcher knows is missing, ask them for it in "
    "plain words."
)
#: What shows the study moved: the researcher acted or the assistant entered another phase.
MOVED = ("design.researcher_answered", "design.statement", "approval.decided", "design.phase",
         "design.refreshed")  # fmt: skip
CONTINUE = (
    "[platform] Continue the current Design phase from the evidence in the Study Record. "
    "Stop for a researcher decision when the next step belongs to them. When your last words only "
    "asked leave for work that is yours, do it now and tell what it showed."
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


async def _waits_for_the_lock(db, workspace_id, designs) -> bool:
    """Whether every open plan was reviewed, has its statement (the assistant's, or the
    researcher's own) and did not change since: what is left is the researcher's lock."""
    last, reviewed = {}, set()
    for kind, actor, design in await db.execute(
        select(StudyRecord.kind, StudyRecord.actor_kind, StudyRecord.object_id).where(
            StudyRecord.workspace_id == workspace_id,
            StudyRecord.kind.in_(
                ("design.statement", "design.decided", "design.refreshed", service.DRY_RUN,
                 service.CRITIQUE)
            ),
        ).order_by(StudyRecord.seq)
    ):  # fmt: skip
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
        run_id = await selected_run_id(db, workspace_id)
        if run_id is None:  # accepting a link opens no Run: the researcher starts it
            return
        requested_run.set((workspace_id, run_id))  # this task's own context: the turn stays in it
        query = select(AgentSession).where(
            AgentSession.workspace_id == workspace_id, AgentSession.role == Role.ASSISTANT,
            AgentSession.design_id.is_(None),
        )  # fmt: skip
        query = await current_sessions(db, workspace_id, query)
        sessions = list(await db.scalars(query.order_by(AgentSession.created_at.desc())))
        if any(session.status != "idle" for session in sessions):
            return
        session = next((s for s in sessions if s.created_by == user_id), None)
        go_on = CONTINUE
        if not received:
            if session is None:
                return
            designs = await service.designs_of(db, workspace_id)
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
            asked = next((i for i, r in enumerate(records) if r.kind == ASKED), len(records))
            if any(r.kind == "design.refreshed" for r in records[:asked]):
                go_on += CORRECTED
        if session is None:
            session = AgentSession(
                workspace_id=workspace_id, run_id=run_id, role=Role.ASSISTANT, status="idle",
                created_by=user_id,
            )  # fmt: skip
            db.add(session)
            await db.flush()
        await append_record(
            db, workspace_id, kind=ASKED, actor_kind="platform", actor_user_id=user_id,
            payload={"session_id": str(session.id), "nudge": not received,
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
