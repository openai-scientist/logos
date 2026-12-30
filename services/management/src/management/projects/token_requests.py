"""Requests for a higher monthly token limit: asked by a member, answered by a Project Manager.

A request stands for the month it was asked in: when the tokens start again there is nothing left
to answer. Raising the limit answers every open request of the project, wherever it was raised."""

import math
from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import UUID

from sqlalchemy import or_, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import aliased

from management.audit.service import record_audit
from management.core.clock import as_utc
from management.core.errors import APIError
from management.core.roles import ProjectRole
from management.identity.models import User, UserStatus
from management.inbox.service import InboxItem, register_inbox_provider
from management.notifications.service import notify_project_members, tell_project_changed
from management.projects.models import Project, ProjectMembership, TokenRequestRecord
from management.projects.schemas.spending import TokenRequestItem
from management.projects.settings_service import get_snapshot, patch_section
from management.projects.spending_service import read_allowance
from management.projects.token_ceiling import ceiling_of

REQUESTED, DECIDED = "project.tokens_requested", "project.tokens_decided"
OPEN, APPROVED, REJECTED = "open", "approved", "rejected"
#: One member asks the Project Managers for more tokens at most this often.
ASK_AGAIN_AFTER = timedelta(hours=8)
SHOWN = 20


def _name(user: User | None) -> str | None:
    return None if user is None else user.display_name or user.email


async def ask(
    db: AsyncSession, project_id: UUID, user_id: UUID, message: str, request_id: str | None
) -> TokenRequestRecord:
    """The member's request, or the open one asked again. The caller holds the project lock."""
    now = datetime.now(UTC)
    last = await db.scalar(
        select(TokenRequestRecord)
        .where(
            TokenRequestRecord.project_id == project_id,
            TokenRequestRecord.requested_by_user_id == user_id,
        )
        .order_by(TokenRequestRecord.created_at.desc())
        .limit(1)
    )
    # more tokens can run out again at once: only a request not granted makes the member wait
    if last is not None and last.status != APPROVED:
        left = as_utc(last.asked_at) + ASK_AGAIN_AFTER - now
        if left > timedelta(0):
            raise APIError(
                429,
                "ALREADY_ASKED",
                "A Project Manager turned your last request down. Ask again later."
                if last.status == REJECTED
                else "You already asked the Project Manager for more tokens. Give them time to "
                "answer.",
                retry_after=math.ceil(left.total_seconds()),
            )
    if last is not None and last.status == OPEN:
        # one that a past month left unanswered starts anew; one of this month keeps its place
        if as_utc(last.expires_at) <= now:
            last.created_at = now
        row = last
        row.message = message or row.message
    else:
        row = TokenRequestRecord(
            project_id=project_id,
            requested_by_user_id=user_id,
            message=message or None,
            status=OPEN,
            created_at=now,
        )
        db.add(row)
    row.asked_at = now
    row.expires_at = (await read_allowance(db, project_id)).resets_at
    record_audit(
        db,
        actor_user_id=user_id,
        action=REQUESTED,
        resource_type="project",
        resource_id=project_id,
        project_id=project_id,
        request_id=request_id,
    )
    await notify_project_members(
        db,
        project_id,
        "tokens_requested",
        actor_user_id=user_id,
        roles=(ProjectRole.MANAGER,),
        note=message or None,
    )
    await tell_project_changed(db, project_id)
    await db.flush()
    return row


async def listed(
    db: AsyncSession, project_id: UUID, *, only_user_id: UUID | None
) -> list[TokenRequestItem]:
    """The requests of the project, or those of one member, the latest first. One left open by a
    past month is not listed: nobody has to answer it any more."""
    asker, decider = aliased(User), aliased(User)
    query = (
        select(TokenRequestRecord, asker, decider)
        .join(asker, asker.id == TokenRequestRecord.requested_by_user_id)
        .outerjoin(decider, decider.id == TokenRequestRecord.decided_by_user_id)
        .where(
            TokenRequestRecord.project_id == project_id,
            or_(
                TokenRequestRecord.status != OPEN,
                TokenRequestRecord.expires_at > datetime.now(UTC),
            ),
        )
        .order_by(TokenRequestRecord.created_at.desc())
        .limit(SHOWN)
    )
    if only_user_id is not None:
        query = query.where(TokenRequestRecord.requested_by_user_id == only_user_id)
    return [
        TokenRequestItem(
            id=str(row.id),
            status=row.status,
            requested_by_user_id=str(row.requested_by_user_id),
            requested_by=_name(who) or "",
            message=row.message,
            created_at=as_utc(row.created_at),
            asked_at=as_utc(row.asked_at),
            decided_by_user_id=None if by is None else str(by.id),
            decided_by=_name(by),
            decided_at=None if row.decided_at is None else as_utc(row.decided_at),
            reason=row.reason,
            token_limit=row.token_limit,
        )
        for row, who, by in (await db.execute(query)).all()
    ]


async def _open(db: AsyncSession, project_id: UUID) -> list[TokenRequestRecord]:
    return list(
        await db.scalars(
            select(TokenRequestRecord).where(
                TokenRequestRecord.project_id == project_id,
                TokenRequestRecord.status == OPEN,
                TokenRequestRecord.expires_at > datetime.now(UTC),
            )
        )
    )


async def _answer(
    db: AsyncSession,
    row: TokenRequestRecord,
    status: str,
    *,
    by: UUID,
    request_id: str | None,
    reason: str | None = None,
    token_limit: int | None = None,
) -> None:
    row.status, row.decided_by_user_id, row.decided_at = status, by, datetime.now(UTC)
    row.reason, row.token_limit = reason, token_limit
    if status == REJECTED:
        note = f"rejected: {reason}"
    elif token_limit is None:
        note = "approved: work now goes on past the limit"
    else:
        note = f"approved: the limit is now {token_limit:,} tokens a month"
    record_audit(
        db,
        actor_user_id=by,
        action=DECIDED,
        resource_type="project",
        resource_id=row.project_id,
        project_id=row.project_id,
        request_id=request_id,
        details={"decision": status, "requested_by": str(row.requested_by_user_id)},
    )
    await notify_project_members(
        db,
        row.project_id,
        "tokens_decided",
        actor_user_id=by,
        only_user_id=row.requested_by_user_id,
        exclude_user_id=by,
        note=note,
    )


def _raised(before: dict[str, Any], after: dict[str, Any]) -> bool:
    """Whether the agents may use more than before: a higher limit, or one that stops nothing."""
    if before["at_limit"] != "notify" and after["at_limit"] == "notify":
        return True
    return after["token_limit"] > before["token_limit"]


async def settle_raised(
    db: AsyncSession,
    project_id: UUID,
    before: dict[str, Any],
    after: dict[str, Any],
    *,
    by: UUID,
    request_id: str | None,
) -> None:
    """Answer the open requests when a change of the settings gave what they ask for."""
    if not _raised(before, after):
        return
    rows = await _open(db, project_id)
    for row in rows:
        await _answer(
            db, row, APPROVED, by=by, request_id=request_id,
            token_limit=(
                after["token_limit"] if after["token_limit"] > before["token_limit"] else None
            ),
        )  # fmt: skip
    if rows:
        await tell_project_changed(db, project_id)


async def decide(
    db: AsyncSession,
    project_id: UUID,
    token_request_id: UUID,
    *,
    approve: bool,
    token_limit: int | None,
    reason: str,
    by: UUID,
    request_id: str | None,
) -> None:
    """Raise the monthly limit, which answers every open request, or turn this one down with a
    reason. The caller holds the project lock."""
    row = next((r for r in await _open(db, project_id) if r.id == token_request_id), None)
    if row is None:
        raise APIError(409, "NOT_WAITING", "This request does not wait for an answer any more.")
    if not approve:
        if not reason:
            raise APIError(422, "REASON_REQUIRED", "Say why you turn this request down.")
        await _answer(db, row, REJECTED, by=by, request_id=request_id, reason=reason)
        await tell_project_changed(db, project_id)
        return
    now = await get_snapshot(db, project_id)
    before = now.sections["spending"]
    # what applies: a limit saved before the administrator lowered the ceiling is cut to it
    current = min(before["token_limit"], await ceiling_of(db, project_id))
    if token_limit is None or token_limit <= current:
        raise APIError(
            422,
            "LIMIT_NOT_RAISED",
            f"Enter a limit above the current {current:,} tokens a month.",
        )
    saved = await patch_section(
        db,
        project_id=project_id,
        section="spending",
        version=now.version,
        values={"token_limit": token_limit},
        actor_user_id=by,
        request_id=request_id,
    )
    await settle_raised(
        db, project_id, before, saved.sections["spending"], by=by, request_id=request_id
    )


async def _waiting(db: AsyncSession, user_id: UUID) -> list[InboxItem]:
    """The open requests of the projects the member manages, from members still in them."""
    mine, theirs = aliased(ProjectMembership), aliased(ProjectMembership)
    rows = await db.execute(
        select(TokenRequestRecord, Project, User)
        .join(Project, Project.id == TokenRequestRecord.project_id)
        .join(User, User.id == TokenRequestRecord.requested_by_user_id)
        .join(mine, mine.project_id == Project.id)
        .join(
            theirs,
            (theirs.project_id == Project.id) & (theirs.user_id == User.id),
        )
        .where(
            TokenRequestRecord.status == OPEN,
            TokenRequestRecord.expires_at > datetime.now(UTC),
            TokenRequestRecord.requested_by_user_id != user_id,
            Project.archived_at.is_(None),
            mine.user_id == user_id,
            mine.status == "active",
            mine.role_code == ProjectRole.MANAGER,
            theirs.status == "active",
            User.status == UserStatus.ACTIVE,
        )
    )
    return [
        InboxItem(
            kind="token_request",
            id=str(row.id),
            created_at=as_utc(row.created_at),
            project_id=str(project.id),
            project_name=project.name,
            title="Request for more tokens",
            summary=f"{_name(who)} asks for a higher monthly limit",
            data={"project_slug": project.slug, "step": "decide"},
        )
        for row, project, who in rows.all()
    ]


register_inbox_provider("token_request", _waiting)
