"""A walk carries itself: when a turn ends with work left and nothing waits for the researcher,
the platform starts the next one.

The researcher answers cards (an option, or their own words beside them) and writes no message to
keep a study going. Design and Execution started their own next turn; in Data and Question a turn
that ended early left the study standing until somebody wrote "go on" (trials 16 to 18 of
2026-12-27). What is left is what the assistant's own turn is told (``settle_of``), asked again."""

from __future__ import annotations

import asyncio
import inspect
import logging
from itertools import takewhile
from uuid import UUID

from logos_agent import Role
from sqlalchemy import select

from management.core.errors import APIError
from management.workspace import kinds, phases, runs
from management.workspace.models import StudyRecord, Workspace
from management.workspace.record import (
    Actor,
    append_record,
    study_reads,
    study_writes,
    work_of,
)

logger = logging.getLogger(__name__)

GOES_ON = "walk.goes_on"
WALK = (GOES_ON, "phase.entered", "tool.finished", "turn.started")
#: a card the researcher answered
ANSWERED = "approval.decided"
#: the turns in a row the platform starts in one phase with no act of the researcher: a study that
#: works on there by then is moved to the next phase by the platform, what it owes carried; back
#: in a phase it was moved out of, it waits for them instead of spending
IN_A_PHASE = 3
CARDS = (
    "[platform] {left}\nThe researcher answers cards and writes no messages: what only they can "
    "say, put to them with ask_researcher, with options they can tap. What you can decide, "
    "decide, and say what you assumed."
)

_tasks: set[asyncio.Task] = set()


def settle_of(app_state, workspace: Workspace, actor: Actor, phase, until: str | None = None):
    """The settle hook of the assistant of a phased kind: what is left when it answered."""
    kind = kinds.kind_of(workspace.kind)
    if kind.hanging is not None:
        return kind.hanging(app_state, workspace.id, actor, phase, until)
    if kind.plan is None or (kind.plan.by_code and kind.handing_on is None):
        return None
    at_last = None if kind.handing_on is None else kind.handing_on(app_state, workspace.id)
    return phases.going_on(phase, kind.plan.keys[-1], at_last)


def turn_ended(app_state, workspace_id: UUID, user_id: UUID) -> None:
    """``WorkspaceKind.turn_ended`` of the kinds with no initiative of their own."""
    if not getattr(app_state, "walks_carry_on", True):
        return

    async def work() -> None:
        try:
            await _go_on(app_state, workspace_id, user_id)
        except APIError as error:  # the study was ended, or its budget is spent
            logger.info("the walk stays where it is: %s", error.code)
        except Exception as error:  # noqa: BLE001 - background failures never quote study data
            logger.warning("the walk did not go on: %s", type(error).__name__)

    task = asyncio.create_task(work(), name=work_of(workspace_id))
    _tasks.add(task)
    task.add_done_callback(_tasks.discard)


def _acted(r: StudyRecord) -> bool:
    """Whether the researcher did it: a turn the platform started is written under their name, and
    the answer to a card under the assistant's, whose turn waited for it."""
    if r.kind == "turn.started":
        return not str(r.payload.get("text")).startswith("[platform]")
    if r.kind == ANSWERED:
        return True
    return r.actor_kind == "user" and r.kind not in ("run.started", *WALK)


def _works(rows: list[StudyRecord]) -> bool:
    """Whether another turn may move the study: the last one the platform started did something.
    ``rows``: the records since the researcher last acted, the latest first."""
    kinds_ = [r.kind for r in rows]
    return GOES_ON not in kinds_ or "tool.finished" in kinds_[: kinds_.index(GOES_ON)]


def _stays(rows: list[StudyRecord]) -> bool:
    """Whether the platform started ``IN_A_PHASE`` turns in this phase already."""
    here = [r.kind for r in takewhile(lambda r: r.kind != "phase.entered", rows)]
    return here.count(GOES_ON) >= IN_A_PHASE


def _moved_out(rows: list[StudyRecord], phase: str) -> bool:
    """Whether the platform moved the study out of ``phase`` already."""
    return any(r.payload.get("by") == "platform" and r.payload.get("from_phase") == phase
               for r in rows if r.kind == "phase.entered")  # fmt: skip


async def _since_they_acted(db, workspace_id: UUID) -> list[StudyRecord]:
    rows = await db.scalars(
        select(StudyRecord).where(
            StudyRecord.workspace_id == workspace_id,
            (StudyRecord.actor_kind == "user") | StudyRecord.kind.in_((*WALK, ANSWERED)),
        ).order_by(StudyRecord.seq.desc())
    )  # fmt: skip
    return [r for r in takewhile(lambda r: not _acted(r), rows)
            if r.payload.get("role") != Role.CRITIC]  # fmt: skip


async def _left(settle) -> str | None:
    left = settle and settle()
    return await left if inspect.isawaitable(left) else left


async def _go_on(app_state, workspace_id: UUID, user_id: UUID) -> None:
    from management.workspace.turns import free_session, start  # it starts what ends a turn

    async with study_reads(app_state, workspace_id) as db:
        workspace = await db.get(Workspace, workspace_id)
        run = None if workspace is None else await runs.may_work(db, workspace_id, "code")
        # a goal put before them is a card too: another turn would take it away unanswered
        if (
            run is None
            or workspace.kind == "data"
            and runs.goal_review(
                await runs._records_between(db, workspace_id, run.id, run.start_seq, None)
            )
        ):
            return
    actor = Actor("agent", user_id, f"{Role.ASSISTANT}:platform")
    phase = phases.reader(app_state, workspace_id, actor)
    until = (run.data.get("plan") or {}).get("until")
    if not (left := await _left(settle_of(app_state, workspace, actor, phase, until))):
        return
    at = (await phase()).key
    async with study_writes(app_state, workspace_id) as db:
        await runs.may_work(db, workspace_id, "code")
        if await free_session(db, app_state, workspace_id, user_id) is None:
            return  # it works, or a card waits
        since = await _since_they_acted(db, workspace_id)
    if _works(since) and _stays(since):
        platform = Actor("platform", user_id, "platform")
        why = "the work stayed in this phase without closing it"
        if _moved_out(since, at) or not await phases.pass_on(
            app_state, workspace, platform, at, why
        ):
            return
        # the phase the Run stops after is entered here, not worked yet: ``until`` is not asked
        left = await _left(settle_of(app_state, workspace, actor, phase))
        if not left:
            return
    async with study_writes(app_state, workspace_id) as db:
        workspace = await db.get(Workspace, workspace_id, with_for_update=True)
        await runs.may_work(db, workspace_id, "code")
        since = await _since_they_acted(db, workspace_id)
        if not _works(since) or _stays(since):
            return
        session = await free_session(db, app_state, workspace_id, user_id)
        if session is None:  # it works, or a card waits
            return
        await append_record(
            db, workspace_id, kind=GOES_ON, actor_kind="platform", actor_user_id=user_id,
            payload={"session_id": str(session.id), "summary": "The study goes on by itself."},
        )  # fmt: skip
    await start(
        app_state, workspace, session, user_id, CARDS.format(left=left),
        title=workspace.kind.capitalize(), by="code",
    )  # fmt: skip
