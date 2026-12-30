"""Tells whoever started a Run that it stopped and waits for a person.

What waits is read the way the Platform's inbox reads it (``waiting``): an open Run nothing works
in. It is looked at a moment after something ended, so neither what goes on by itself (the next
step of code, a turn that starts another) nor who answers at once causes a notice."""

import asyncio
import logging
from uuid import UUID

from sqlalchemy import delete, select

from management.core.errors import APIError
from management.notifications.notification_stream import notifications_changed
from management.notifications.service import notify_project_members
from management.projects.models import Notification
from management.workspace import continuity, pending
from management.workspace import run_waiting as waiting
from management.workspace.models import AgentSession, Workspace

logger = logging.getLogger(__name__)

NOTICE = "run_awaiting_review"
#: Seconds between the end of the work and the look at whether the Run waits.
GRACE = 20.0

_watching: dict[tuple[UUID, str], asyncio.Task] = {}


async def drop_notice(db, run_id: str, user_id: UUID | None = None) -> list[str]:
    """Take back the notices that this Run waits, read ones too: they say what is no longer so,
    and one Run shows in the bell once. The notes of the unread ones."""
    where = [
        Notification.kind == NOTICE,
        Notification.subject_id == run_id,
        *([Notification.recipient_user_id == user_id] if user_id is not None else []),
    ]
    old = list(await db.scalars(select(Notification).where(*where)))
    if old:
        await db.execute(delete(Notification).where(Notification.id.in_([n.id for n in old])))
        for notice in old:
            notifications_changed(db, notice.recipient_user_id)
    return [notice.note or "" for notice in old if notice.read_at is None]


async def _why(db, workspace: Workspace, run_id: str, given_up: bool) -> str | None:
    """``asks``: a question of the agent is open. ``failed``: its last turn broke off. ``paused``:
    it ended its turn. None: nothing to say, a person stopped it or it goes on by itself."""
    asks = await db.scalar(
        select(AgentSession.id)
        .where(
            AgentSession.workspace_id == workspace.id,
            AgentSession.run_id == run_id,
            AgentSession.status == "waiting_approval",
            AgentSession.role == "assistant",
        )
        .limit(1)
        .execution_options(include_all_runs=True)
    )
    if asks is not None:
        return "asks"
    ends = await continuity.ends_of(db, workspace.id)
    status = ends[0].payload.get("status") if ends else "done"
    if status == "cancelled":
        return None
    if status in continuity.CUT:
        return "failed" if given_up or continuity.gave_up(ends) else None
    return "paused" if status == "done" else "failed"


async def tell(app_state, workspace_id: UUID, run_id: str, *, given_up: bool = False) -> None:
    """Notify the starter of the Run when it is open and nothing works in it. The notice they
    have of this Run is replaced, never added to."""
    async with app_state.session_factory() as db:
        # outside a request the session does not reach the open pages by itself
        if (hub := getattr(app_state, "notification_hub", None)) is not None:
            hub.bind(db)
        workspace = await db.get(Workspace, workspace_id)
        if workspace is None or workspace.kind not in waiting.RUN_NAMES:
            return
        rows = (await db.execute(pending.stage_runs([workspace.project_id]))).all()
        found = [(row, w) for row, w in rows if str(row.object_id) == run_id]
        if not found or found[0][0].actor_user_id is None:
            return
        if await waiting.working(db, found):
            return
        why = await _why(db, workspace, run_id, given_up)
        if why is None:
            return
        started = found[0][0]
        note = f"{why}: {(started.payload.get('data') or {}).get('title') or 'Untitled run'}"
        old = await drop_notice(db, run_id, started.actor_user_id)
        await notify_project_members(
            db,
            workspace.project_id,
            NOTICE,
            only_user_id=started.actor_user_id,
            note=note,
            workspace_id=workspace.id,
            subject_id=run_id,
            # an answer in a conversation is no mail, nor is what a mail already said
            email=why != "paused" and not old,
        )
        await db.commit()


def watch(app_state, workspace_id: UUID, run_id: str | None, *, given_up: bool = False) -> None:
    """Look in a moment whether the Run waits. A later call for the same Run replaces this one."""
    if not run_id:
        return
    key = (workspace_id, run_id)
    if (earlier := _watching.pop(key, None)) is not None:
        earlier.cancel()

    async def look() -> None:
        try:
            await asyncio.sleep(GRACE)
            await tell(app_state, workspace_id, run_id, given_up=given_up)
        except APIError as error:
            logger.info("a waiting run was not told: %s", error.code)
        except Exception as error:  # noqa: BLE001 - a notice never breaks the work it is about
            logger.warning("a waiting run was not told: %s", type(error).__name__)
        finally:
            if _watching.get(key) is asyncio.current_task():
                del _watching[key]

    _watching[key] = asyncio.create_task(look())
