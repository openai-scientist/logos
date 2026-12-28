"""What the question Workspace starts when a phase is entered (``WorkspaceKind.entered``)."""

from __future__ import annotations

import asyncio
import logging
from uuid import UUID

from logos_data.review import COMPLETE
from logos_question import phases

from management.workspace import review as reviews
from management.workspace.models import Workspace
from management.workspace.question import store
from management.workspace.record import study_reads, study_writes, work_of
from management.workspace.turns import free_session, start

logger = logging.getLogger(__name__)

GREET = (
    "[platform] The approved Data package arrived. Read the pinned inputs and what was settled "
    "before this Workspace. When they say what the "
    "researcher wants to know, in their own words, frame the question from it and go on. When "
    "they do not, find what the table could tell them that they would act on, and put the most "
    "useful of it to them as your reading, with what they could do with the answer."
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
    "The study is at the handoff and nothing is published yet: question_request_handoff puts it "
    "to the researcher. When it refuses the package, repair what it names, or end the turn "
    "saying what stands in the way."
)

_starting: set[asyncio.Task] = set()


def handing_on(app_state, workspace_id: UUID):
    """What is left at the handoff: to ask the researcher, until the study is published."""

    async def check() -> str | None:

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

    task = asyncio.create_task(begin(), name=work_of(workspace_id))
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

    async with study_writes(app_state, workspace_id) as db:
        workspace = await db.get(Workspace, workspace_id, with_for_update=True)
        session = await free_session(db, app_state, workspace_id, user_id)
    if session is None:
        return False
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

    reviews.background_of(app_state).start(
        workspace_id, lambda: _review(app_state, workspace_id, user_id)
    )


async def restarted(app_state, workspace, rows) -> None:
    """The server stopped under the review: it starts again, unless one stands."""
    entered(app_state, workspace.id, rows[-1].actor_user_id, REVIEW_FROM)


async def _review(app_state, workspace_id: UUID, user_id: UUID) -> None:
    """The review, unless one stands; the agent's review tools wait for it."""
    # the critic imports the agent, which imports this module
    from management.workspace.question.critic import critique

    async with study_reads(app_state, workspace_id) as db:
        workspace = await db.get(Workspace, workspace_id)
        record = await store.load(db, workspace)
    # one round by default: a completed review stands, the researcher asks for another
    found = phases.critique_of(record)
    if phases.critique_state(record) in COMPLETE or (found and found.state == "done"):
        return
    await critique(app_state, workspace, user_id, "code")
