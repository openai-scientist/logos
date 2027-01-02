"""Who a Workspace is given to. A project may hold several datasets, each prepared and studied in
a Workspace of its own: the Project Manager gives each to the member who runs it, by when.

An assignment is an event of the Workspace (``workspace.assigned``), as a question given to a
member to design is (``design.assigned``): a new one replaces the last, one that names nobody
takes it back, and the Workspace's record keeps them all. It says who answers for the work. It
takes no right from the other members: what each may do follows their role in the project."""

from datetime import date
from typing import Any
from uuid import UUID

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from management.core.errors import APIError
from management.core.roles import ProjectRole
from management.identity.models import User, UserStatus
from management.notifications.service import notify_project_members
from management.projects.models import ProjectMembership
from management.workspace.models import StudyRecord, Workspace
from management.workspace.record import append_record

ASSIGNED = "workspace.assigned"
#: the roles that work in a Workspace; a Reviewer reads what is sent to review
WORKS = (ProjectRole.MANAGER, ProjectRole.RESEARCHER)


async def _members(db: AsyncSession, project_id: UUID) -> set[str]:
    """The members a Workspace may be given to: active, in a role that contributes."""
    found = await db.scalars(
        select(ProjectMembership.user_id)
        .join(User, User.id == ProjectMembership.user_id)
        .where(
            ProjectMembership.project_id == project_id,
            ProjectMembership.status == "active",
            ProjectMembership.role_code.in_(WORKS),
            User.status == UserStatus.ACTIVE,
        )
    )
    return {str(user_id) for user_id in found}


async def assigned(db: AsyncSession, project_id: UUID) -> dict[UUID, dict[str, Any]]:
    """The assignment each Workspace of the project now stands under. One given to a member who
    has since left, or no longer works in the project, stands no more."""
    last = (
        select(StudyRecord.workspace_id, func.max(StudyRecord.seq).label("seq"))
        .join(Workspace, Workspace.id == StudyRecord.workspace_id)
        .where(Workspace.project_id == project_id, StudyRecord.kind == ASSIGNED)
        .group_by(StudyRecord.workspace_id)
        .subquery()
    )
    rows = list(
        await db.scalars(
            select(StudyRecord).join(
                last,
                (StudyRecord.workspace_id == last.c.workspace_id) & (StudyRecord.seq == last.c.seq),
            )
        )
    )
    if not rows:
        return {}
    members = await _members(db, project_id)
    return {
        row.workspace_id: row.payload
        for row in rows
        if (row.payload or {}).get("assignee_user_id") in members
    }


async def assign(
    writes: AsyncSession,
    workspace: Workspace,
    *,
    assignee_user_id: UUID | None,
    due: date | None,
    actor_user_id: UUID,
) -> dict[str, Any]:
    """Give the Workspace to a member, or to nobody, and tell the member."""
    given = None if assignee_user_id is None else str(assignee_user_id)
    if given is not None and given not in await _members(writes, workspace.project_id):
        raise APIError(
            422,
            "ASSIGNEE_NOT_A_MEMBER",
            "Choose an active Project Manager or Researcher of this project",
        )
    before = (await assigned(writes, workspace.project_id)).get(workspace.id) or {}
    row = await append_record(
        writes,
        workspace.id,
        kind=ASSIGNED,
        payload={
            "summary": f"Gave Workspace {workspace.name} to a member."
            if given
            else f"Took Workspace {workspace.name} back from its member.",
            "assignee_user_id": given,
            "due": due.isoformat() if given and due else None,
        },
        actor_kind="user",
        actor_user_id=actor_user_id,
    )
    if given and before.get("assignee_user_id") != given:
        await notify_project_members(
            writes,
            workspace.project_id,
            "workspace_assigned",
            actor_user_id=actor_user_id,
            only_user_id=assignee_user_id,
            exclude_user_id=actor_user_id,
            note=workspace.name + (f", due {due.isoformat()}" if due else ""),
            workspace_id=workspace.id,
        )
    return row.payload
