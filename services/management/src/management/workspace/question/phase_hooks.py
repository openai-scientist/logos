"""What the question Workspace starts when a phase is entered (``WorkspaceKind.entered``)."""

from __future__ import annotations

from uuid import UUID

#: The phase whose entry starts the independent review: the critique, where the research is
#: complete, so the review runs while the agent repairs and is ready before the handoff.
REVIEW_FROM = "critique"
#: The phase whose entry starts the review's blind analysis in the background: it reads the
#: brief alone (purpose, framing, intake, the data stage's handoff), settled by then.
BLIND_FROM = "hypothesis"


def entered(app_state, workspace_id: UUID, user_id: UUID, phase: str) -> None:
    """Start the review in the background once the Workspace enters its last phase; in guided
    mode it is held for the researcher (``ready``). Entering the hypotheses starts its blind
    analysis ahead, which reads the brief alone."""
    if phase == BLIND_FROM:
        from management.workspace.question.critic import blind_ahead

        blind_ahead(app_state, workspace_id, user_id)
        return
    if phase != REVIEW_FROM:
        return
    from management.workspace import final_review, ready

    async def held_or_reviewed() -> None:
        if await ready.guided(app_state, workspace_id):
            await ready.hold(
                app_state, workspace_id, "question.review",
                "the independent review of the question, on its own model.",
            )  # fmt: skip
        else:
            await _review(app_state, workspace_id, user_id)

    final_review.background_of(app_state).start(workspace_id, held_or_reviewed)


async def start_review(app_state, workspace_id: UUID, user_id: UUID, _argument: str) -> None:
    """The researcher's go-on for the review held in guided mode: it starts in the background."""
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
