"""What the question Workspace starts when a phase is entered (``WorkspaceKind.entered``)."""

from __future__ import annotations

import asyncio
import logging
from uuid import UUID

logger = logging.getLogger(__name__)

GREET = (
    "[platform] The approved Data package arrived. Read the pinned inputs and what was settled "
    "before this Workspace. When they say what the "
    "researcher wants to know, in their own words, frame the question from it and go on. When "
    "they do not, ask the researcher only that: what they want to know, and what they would do "
    "with the answer."
)

#: What it is told when the researcher chose the main question on the screen.
CHOSEN = (
    "[platform] The researcher chose the main question. Read it, then go on with the study up to "
    "the handoff."
)
#: What it is told when the researcher asked to hand on and the platform refused.
NOT_READY = (
    "[platform] The researcher asked to hand the study on and it is not ready: {why}\nDo what is "
    "missing, then ask them again with question_request_handoff."
)
HAND_ON = (
    "The study is at the handoff and nothing is published yet. Do not end the turn: read "
    "question_preview_handoff, repair what it refuses, then call question_request_handoff, which "
    "waits for the researcher."
)

_starting: set[asyncio.Task] = set()


def handing_on(app_state, workspace_id: UUID):
    """What is left at the handoff: to ask the researcher, until the study is published."""

    async def check() -> str | None:
        from logos_question import phases

        from management.workspace.models import Workspace
        from management.workspace.question import store
        from management.workspace.record import study_reads

        async with study_reads(app_state, workspace_id) as db:
            record = await store.load(db, await db.get(Workspace, workspace_id))
        return None if phases.handed_of(record) is not None else HAND_ON

    return check


def received(app_state, workspace_id: UUID, user_id: UUID) -> None:
    """Start the assistant once a package is accepted, so the researcher need not tell it to
    begin."""
    go_on(app_state, workspace_id, user_id, GREET)


def go_on(app_state, workspace_id: UUID, user_id: UUID, text: str) -> None:
    """Start a turn of the assistant on ``text``, unless one runs or waits already."""

    async def begin() -> None:
        try:
            await _start(app_state, workspace_id, user_id, text)
        except Exception as error:  # noqa: BLE001 - the researcher can still begin by hand
            logger.warning("the question assistant did not start: %s", type(error).__name__)

    task = asyncio.create_task(begin())
    _starting.add(task)
    task.add_done_callback(_starting.discard)


async def finish_refused(app_state, workspace_id: UUID, user_id: UUID, error) -> None:
    """The researcher asked to hand on too early: the assistant does what is missing. The refusal
    stands, and says so only when the assistant did start."""
    if error.code not in ("REVIEW_REQUIRED", "QUESTION_REFUSED"):
        return
    try:
        started = await _start(
            app_state, workspace_id, user_id, NOT_READY.format(why=error.message)
        )
    except Exception as failed:  # noqa: BLE001 - the refusal is what the researcher must read
        logger.warning("the question assistant did not start: %s", type(failed).__name__)
        return
    if started:
        error.message += (
            " The assistant is doing what is missing and will ask you to hand on when it is ready."
        )


async def _start(app_state, workspace_id: UUID, user_id: UUID, text: str) -> bool:
    """Whether a turn started: none does while the assistant works or waits."""
    from logos_agent import Role
    from sqlalchemy import select

    from management.workspace.design.assistant import start
    from management.workspace.models import AgentSession, Workspace
    from management.workspace.record import study_writes
    from management.workspace.run_scope import requested_run, selected_run_id
    from management.workspace.session_scope import current_sessions

    async with study_writes(app_state, workspace_id) as db:
        workspace = await db.get(Workspace, workspace_id, with_for_update=True)
        run_id = await selected_run_id(db, workspace_id)
        if run_id is None:  # accepting a package opens no Run: the researcher starts it
            return False
        requested_run.set((workspace_id, run_id))  # the turn stays in this Run
        query = select(AgentSession).where(
            AgentSession.workspace_id == workspace_id, AgentSession.role == Role.ASSISTANT,
        )  # fmt: skip
        query = await current_sessions(db, workspace_id, query)
        sessions = list(await db.scalars(query.order_by(AgentSession.created_at.desc())))
        if any(s.status != "idle" for s in sessions):
            return False
        session = next((s for s in sessions if s.created_by == user_id), None)
        if session is None:
            session = AgentSession(
                workspace_id=workspace_id, run_id=run_id, role=Role.ASSISTANT, status="idle",
                created_by=user_id,
            )  # fmt: skip
            db.add(session)
            await db.flush()
    await start(app_state, workspace, session, user_id, text, title="Question")
    return True


#: The phase whose entry starts the independent review: the critique, where the research is
#: complete, so the review runs while the agent repairs and is ready before the handoff.
REVIEW_FROM = "critique"
#: The phase whose entry starts the review's blind analysis in the background: it reads the
#: brief alone (purpose, framing, intake, the data stage's handoff), settled by then.
BLIND_FROM = "hypothesis"


def entered(app_state, workspace_id: UUID, user_id: UUID, phase: str) -> None:
    """Start the review in the background once the Workspace enters its last phase.
    Entering the hypotheses starts its blind analysis ahead, which reads the brief alone."""
    if phase == BLIND_FROM:
        from management.workspace.question.critic import blind_ahead

        blind_ahead(app_state, workspace_id, user_id)
        return
    if phase != REVIEW_FROM:
        return
    from management.workspace import final_review

    final_review.background_of(app_state).start(
        workspace_id, lambda: _review(app_state, workspace_id, user_id)
    )


async def _review(app_state, workspace_id: UUID, user_id: UUID) -> None:
    """The review, unless a current one stands, or the Run's round is spent and what is handed
    holds nothing new to it; the agent's review tools wait for it."""
    from logos_question import phases

    from management.workspace import final_review
    from management.workspace.models import Workspace
    from management.workspace.question import store
    from management.workspace.question.critic import critique  # the critic reads the registry
    from management.workspace.record import study_reads

    async with study_reads(app_state, workspace_id) as db:
        workspace = await db.get(Workspace, workspace_id)
        record = await store.load(db, workspace)
        if not phases.beyond_review(record) and not await final_review.rounds_available(
            app_state, db, workspace_id
        ):
            return
    # one round by default: a completed review stands, the researcher asks for another
    if phases.critique_state(record) in phases.CRITIQUE_DONE or final_review._reviewed_once(record):
        return
    await critique(app_state, workspace, user_id)
