"""One list of what is waiting for the signed-in user, outside the research runs.

Each kind of item has a provider: a function that returns that user's open items of the kind.
The Platform registers two (project invitations and data-use requests). The run service adds its
own with `register_inbox_provider`, for example a stage that needs a decision, and the list, its
count and the page that shows it pick it up without any other change here.
"""

from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from typing import Any
from uuid import UUID

from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import aliased

from management.datasets.data_use import _members, approver_ids
from management.datasets.models import Dataset, DatasetUseRequest
from management.identity.models import User
from management.projects.models import Project, ProjectMembership


class InboxItem(BaseModel):
    kind: str = Field(
        description="What it is: `project_invitation`, `data_use_request`, or a kind another "
        "service registered. A client that does not know a kind shows `title` and `summary`."
    )
    id: str = Field(description="Unique within its kind.")
    created_at: datetime
    project_id: str | None
    project_name: str | None
    title: str
    summary: str | None = None
    data: dict[str, Any] = Field(
        description="What the client needs to act on it; depends on `kind`."
    )


Provider = Callable[[AsyncSession, UUID], Awaitable[list[InboxItem]]]
_PROVIDERS: dict[str, Provider] = {}


def register_inbox_provider(kind: str, provider: Provider) -> None:
    """Add a kind of item. Registering the same kind again replaces the provider."""
    _PROVIDERS[kind] = provider


def inbox_kinds() -> list[str]:
    return list(_PROVIDERS)


async def collect_inbox(db: AsyncSession, user_id: UUID) -> list[InboxItem]:
    """Every open item of every kind, newest first. A provider that fails is skipped, so one
    broken kind does not empty the inbox."""
    items: list[InboxItem] = []
    for provider in _PROVIDERS.values():
        try:
            items.extend(await provider(db, user_id))
        except Exception:  # noqa: BLE001 - another service's provider must not break the list
            continue
    items.sort(key=lambda item: (item.created_at, item.id), reverse=True)
    return items


def _aware(moment: datetime) -> datetime:
    return moment if moment.tzinfo else moment.replace(tzinfo=UTC)


async def _invitations(db: AsyncSession, user_id: UUID) -> list[InboxItem]:
    inviter = aliased(User)
    rows = await db.execute(
        select(ProjectMembership, Project.name, inviter.display_name, inviter.email)
        .join(Project, Project.id == ProjectMembership.project_id)
        .join(inviter, inviter.id == ProjectMembership.created_by_user_id)
        .where(ProjectMembership.user_id == user_id, ProjectMembership.status == "invited")
    )
    now = datetime.now(UTC)
    items = []
    for membership, project_name, inviter_name, inviter_email in rows.all():
        expires = membership.invite_expires_at
        who = inviter_name or inviter_email
        items.append(
            InboxItem(
                kind="project_invitation",
                id=str(membership.id),
                created_at=_aware(membership.invite_sent_at or membership.created_at),
                project_id=str(membership.project_id),
                project_name=project_name,
                title=f"Invitation to {project_name}",
                summary=f"{who} invited you as {membership.role_code.replace('_', ' ')}.",
                data={
                    "membership_id": str(membership.id),
                    "role": membership.role_code,
                    "invited_by": who,
                    "expires_at": expires.isoformat() if expires else None,
                    "expired": bool(expires and _aware(expires) <= now),
                },
            )
        )
    return items


async def _use_requests(db: AsyncSession, user_id: UUID) -> list[InboxItem]:
    """Open requests to use a dataset that this user may answer."""
    rows = (
        await db.execute(
            select(DatasetUseRequest, Dataset, Project.name)
            .join(Dataset, Dataset.id == DatasetUseRequest.dataset_id)
            .join(Project, Project.id == DatasetUseRequest.project_id)
            .join(
                ProjectMembership,
                (ProjectMembership.project_id == DatasetUseRequest.project_id)
                & (ProjectMembership.user_id == user_id)
                & (ProjectMembership.status == "active"),
            )
            .where(DatasetUseRequest.status == "requested")
        )
    ).all()
    members: dict[UUID, dict[UUID, str]] = {}
    names: dict[UUID, str] = {}
    requester_ids = {request.requester_user_id for request, _, _ in rows}
    if requester_ids:
        for uid, display, email in (
            await db.execute(
                select(User.id, User.display_name, User.email).where(User.id.in_(requester_ids))
            )
        ).all():
            names[uid] = display or email
    items = []
    for request, dataset, project_name in rows:
        roster = members.setdefault(request.project_id, await _members(db, request.project_id))
        if user_id not in approver_ids(dataset, request.requester_user_id, roster):
            continue
        who = names.get(request.requester_user_id, "A member")
        items.append(
            InboxItem(
                kind="data_use_request",
                id=str(request.id),
                created_at=_aware(request.created_at),
                project_id=str(request.project_id),
                project_name=project_name,
                title=f"{who} asks to use {dataset.name}",
                summary=request.purpose,
                data={
                    "request_id": str(request.id),
                    "dataset_id": str(dataset.id),
                    "dataset_name": dataset.name,
                    "requester": who,
                    "purpose": request.purpose,
                },
            )
        )
    return items


register_inbox_provider("project_invitation", _invitations)
register_inbox_provider("data_use_request", _use_requests)
