"""What the question Workspace starts when a phase is entered (``WorkspaceKind.entered``)."""

from __future__ import annotations

from uuid import UUID

from logos_question.phases import PLAN

#: The phase whose entry starts the independent review: the last, where the research is complete,
#: so the review runs while the agent finishes and is ready when the handoff asks for it.
REVIEW_FROM = PLAN.keys[-1]


def entered(app_state, workspace_id: UUID, user_id: UUID, phase: str) -> None:
    """Start the review in the background once the Workspace enters its last phase, unless a
    current one stands or the Run's round is spent; the agent's review tools wait for it."""
    if phase != REVIEW_FROM:
        return
    from logos_question import phases

    from management.workspace import final_review
    from management.workspace.models import Workspace
    from management.workspace.question import store
    from management.workspace.question.critic import critique  # the critic reads the registry
    from management.workspace.record import study_reads

    async def perform() -> None:
        async with study_reads(app_state, workspace_id) as db:
            if not await final_review.rounds_available(app_state, db, workspace_id):
                return
            workspace = await db.get(Workspace, workspace_id)
            record = await store.load(db, workspace)
        if phases.critique_state(record) in phases.CRITIQUE_DONE:
            return
        await critique(app_state, workspace, user_id)

    final_review.background_of(app_state).start(workspace_id, perform)
