"""A Reviewer sees only the runs they were asked to review.

Every route whose path names a project and a run passes through `reviewer_run_scope`: a Reviewer
of that project with no review assignment on the run gets 404, as if the run did not exist. Any
other caller, and a request with no session, is left to the route's own checks.
"""

from datetime import UTC, datetime
from uuid import UUID

from fastapi import Depends, Request
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from management.access.pdp import active_membership
from management.core.errors import APIError
from management.core.roles import ProjectRole
from management.core.security import token_digest
from management.db.session import get_db
from management.identity.models import AuthSession
from management.research.models import ReviewAssignment

#: The assignment states that let a Reviewer read the run: under review, or reviewed. A
#: withdrawn, replaced or declined reviewer reads it no more.
READING_STATES = ("assigned", "closed")


def assigned_runs(user_id):
    """The runs a Reviewer may read, as a subquery."""
    return select(ReviewAssignment.run_id).where(
        ReviewAssignment.reviewer_user_id == user_id,
        ReviewAssignment.state.in_(READING_STATES),
    )


async def is_assigned(db: AsyncSession, run_id: UUID, user_id: UUID) -> bool:
    return (
        await db.scalar(assigned_runs(user_id).where(ReviewAssignment.run_id == run_id).limit(1))
        is not None
    )


async def reviewer_run_scope(
    request: Request, db: AsyncSession = Depends(get_db, scope="function")
) -> None:
    params = request.path_params
    try:
        project_id, run_id = UUID(params["project_id"]), UUID(params["run_id"])
    except (KeyError, ValueError):
        return
    secret = request.cookies.get(request.app.state.settings.session_cookie_name)
    if not secret:
        return
    now = datetime.now(UTC)
    # Only a live session counts: an expired one is left to the route, which answers 401.
    user_id = await db.scalar(
        select(AuthSession.user_id).where(
            AuthSession.token_digest == token_digest(secret),
            AuthSession.revoked_at.is_(None),
            AuthSession.idle_expires_at > now,
            AuthSession.absolute_expires_at > now,
        )
    )
    if user_id is None:
        return
    membership = await active_membership(db, user_id, project_id)
    if membership is None or membership.role_code != ProjectRole.REVIEWER:
        return
    if not await is_assigned(db, run_id, user_id):
        raise APIError(404, "NOT_FOUND", "Run was not found")
