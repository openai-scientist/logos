from datetime import UTC, datetime
from uuid import UUID

from fastapi import Depends, Request
from sqlalchemy import func, select, text
from sqlalchemy.ext.asyncio import AsyncSession

from management.access.pdp import Action, decide, is_platform_admin
from management.core.errors import APIError
from management.core.roles import ProjectRole
from management.core.sessions import Principal, require_active_principal
from management.db.session import get_db
from management.identity.models import User, UserStatus
from management.projects.models import Project, ProjectMembership

__all__ = ["is_platform_admin"]


async def lock_user(db: AsyncSession, user_id: UUID) -> User:
    user = await db.scalar(
        select(User)
        .where(User.id == user_id)
        .with_for_update()
        .execution_options(populate_existing=True)
    )
    if user is None:
        raise APIError(404, "NOT_FOUND", "User was not found")
    return user


def invite_expired(membership: ProjectMembership, now: datetime | None = None) -> bool:
    """True for an invitation that can no longer be accepted. The row itself never changes."""
    if membership.status != "invited" or membership.invite_expires_at is None:
        return False
    expires_at = membership.invite_expires_at
    if expires_at.tzinfo is None:
        # SQLite returns naive datetimes.
        expires_at = expires_at.replace(tzinfo=UTC)
    return expires_at <= (now or datetime.now(UTC))


async def lock_project_scope(db: AsyncSession, project_id: UUID) -> None:
    """Serialize mutations of one project before they lock actor/target user rows."""
    if db.bind and db.bind.dialect.name == "postgresql":
        await db.execute(
            text("SELECT pg_advisory_xact_lock(1805, hashtext(:project_id))"),
            {"project_id": str(project_id)},
        )


async def lock_user_project_scopes(db: AsyncSession, user_id: UUID) -> None:
    project_ids = (
        await db.scalars(
            select(ProjectMembership.project_id)
            .where(ProjectMembership.user_id == user_id, ProjectMembership.status == "active")
            .distinct()
        )
    ).all()
    for project_id in sorted(project_ids, key=str):
        await lock_project_scope(db, project_id)


def _active_members(project_id: UUID):
    return (
        select(func.count())
        .select_from(ProjectMembership)
        .join(User, User.id == ProjectMembership.user_id)
        .where(
            ProjectMembership.project_id == project_id,
            ProjectMembership.status == "active",
            User.status == UserStatus.ACTIVE,
        )
    )


async def active_manager_count(db: AsyncSession, project_id: UUID) -> int:
    return int(
        await db.scalar(
            _active_members(project_id).where(ProjectMembership.role_code == ProjectRole.MANAGER)
        )
        or 0
    )


async def ensure_user_suspension_keeps_project_managers(db: AsyncSession, user: User) -> None:
    """Every project keeps an active Project Manager, so its only one cannot be suspended.

    This holds for a project the user works in alone too: an invitation may be open, and
    the project must not be left to nobody.
    """
    project_ids = (
        await db.scalars(
            select(ProjectMembership.project_id).where(
                ProjectMembership.user_id == user.id,
                ProjectMembership.status == "active",
                ProjectMembership.role_code == ProjectRole.MANAGER,
            )
        )
    ).all()
    for project_id in project_ids:
        other_managers = _active_members(project_id).where(
            User.id != user.id, ProjectMembership.role_code == ProjectRole.MANAGER
        )
        if int(await db.scalar(other_managers) or 0) == 0:
            raise APIError(
                409,
                "LAST_PROJECT_MANAGER",
                "Assign another active Project Manager before suspending this user",
            )


async def get_project(db: AsyncSession, project_id: UUID, *, lock: bool = False) -> Project:
    query = (
        select(Project).where(Project.id == project_id).execution_options(populate_existing=True)
    )
    if lock:
        query = query.with_for_update()
    project = await db.scalar(query)
    if project is None:
        raise APIError(404, "NOT_FOUND", "Project was not found")
    return project


async def require_project_access(
    db: AsyncSession,
    principal: Principal,
    project_id: UUID,
    *,
    manage: bool = False,
    contribute: bool = False,
    lock: bool = False,
) -> tuple[Project, ProjectMembership | None]:
    """Return the project for a member or Platform Admin; anyone else gets 404.

    With ``manage``, a member must be the Project Manager (403 otherwise).
    With ``contribute``, a member must be the Project Manager or a Researcher.
    The membership is None when access comes from the Platform Admin role alone.
    """
    project = await get_project(db, project_id, lock=lock)
    action = (
        Action.PROJECT_MANAGE
        if manage
        else Action.PROJECT_CONTRIBUTE
        if contribute
        else Action.PROJECT_READ
    )
    decision = await decide(db, principal.user.id, action, project_id)
    if decision.reason == "not_member":
        raise APIError(404, "NOT_FOUND", "Project was not found")
    if decision.reason == "role_required":
        role = "Project Manager" if manage else "Project Manager or Researcher"
        raise APIError(403, "ROLE_REQUIRED", f"{role} role is required")
    return project, decision.membership


async def require_platform_admin(
    request: Request,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db),
) -> Principal:
    if not (await decide(db, principal.user.id, Action.PLATFORM_ADMIN)).allowed:
        raise APIError(403, "ROLE_REQUIRED", "Platform Admin role is required")
    request.state.actor_user_id = str(principal.user.id)
    return principal


def ensure_writable_project(project: Project) -> None:
    if project.archived_at is not None:
        raise APIError(409, "PROJECT_ARCHIVED", "Archived project is read-only")
