from datetime import UTC, datetime
from uuid import UUID

from fastapi import Depends, Request
from sqlalchemy import func, select, text
from sqlalchemy.ext.asyncio import AsyncSession

from management.access.pdp import Action, Decision, decide, is_tenant_admin
from management.core.errors import APIError
from management.core.roles import ProjectRole
from management.core.sessions import Principal, require_active_principal
from management.db.session import get_db
from management.identity.models import User, UserStatus
from management.projects.models import Project, ProjectMembership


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
    """Lock the scope of every project the user is active in. The memberships are read again
    after each round, so a project the user joined while the locks were taken is locked too."""
    locked: set[UUID] = set()
    while True:
        project_ids = set(
            await db.scalars(
                select(ProjectMembership.project_id)
                .where(ProjectMembership.user_id == user_id, ProjectMembership.status == "active")
                .distinct()
            )
        )
        new = sorted(project_ids - locked, key=str)
        if not new:
            return
        for project_id in new:
            await lock_project_scope(db, project_id)
            locked.add(project_id)


async def other_managers(db: AsyncSession, project_id: UUID, user_id: UUID) -> int:
    """How many Project Managers the project has besides ``user_id``: while there is one, nobody
    approves what they submitted themselves."""
    return int(
        await db.scalar(
            _active_members(project_id).where(
                ProjectMembership.role_code == ProjectRole.MANAGER,
                ProjectMembership.user_id != user_id,
            )
        )
        or 0
    )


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
        # FOR NO KEY UPDATE: serializes project mutations without blocking the key-share lock
        # each insert of a row that references the project takes. With FOR UPDATE, an engine
        # callback holding its run and inserting such a row deadlocks with a stop holding the
        # project and waiting for that run.
        query = query.with_for_update(key_share=True)
    project = await db.scalar(query)
    if project is None:
        raise APIError(404, "NOT_FOUND", "Project was not found")
    return project


def denial(decision: Decision, *, user_id: UUID, resource_type: str, resource_id, project_id=None):
    """What an audited refusal records: the action, the target, the reason and the policy."""
    return {
        "user_id": user_id,
        "action": str(decision.action),
        "reason": decision.reason,
        "policy_version": decision.policy_version,
        "resource_type": resource_type,
        "resource_id": resource_id,
        # A refusal to someone outside the project is not shown in that project's audit.
        "project_id": project_id if decision.reason == "role_required" else None,
    }


async def require_project_access(
    db: AsyncSession,
    principal: Principal,
    project_id: UUID,
    *,
    manage: bool = False,
    contribute: bool = False,
    lock: bool = False,
) -> tuple[Project, ProjectMembership]:
    """Return the project and the caller's active membership; anyone outside it gets 404.

    With ``manage``, a member must be the Project Manager (403 otherwise).
    With ``contribute``, a member must be the Project Manager or a Researcher.
    A Platform Admin who is not a member is outside the project. Every refusal is audited.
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
    if decision.allowed:
        return project, decision.membership
    denied = denial(
        decision,
        user_id=principal.user.id,
        resource_type="project",
        resource_id=project_id,
        project_id=project_id,
    )
    if decision.reason == "not_member":
        raise APIError(404, "NOT_FOUND", "Project was not found", denied=denied)
    if decision.reason == "tenant_suspended":
        raise APIError(
            403,
            "FORBIDDEN",
            "Your organisation is suspended on this Platform",
            reason="TENANT_SUSPENDED",
            denied=denied,
        )
    role = "Project Manager" if manage else "Project Manager or Researcher"
    raise APIError(403, "ROLE_REQUIRED", f"{role} role is required", denied=denied)


async def require_tenant_admin(
    request: Request,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> Principal:
    """The Tenant Admin of the caller's own tenant; the routes behind it act on that tenant."""
    if not await is_tenant_admin(db, principal.user.id, principal.user.tenant_id):
        raise APIError(403, "ROLE_REQUIRED", "Tenant Admin role is required")
    request.state.actor_user_id = str(principal.user.id)
    return principal


async def require_platform_admin(
    request: Request,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> Principal:
    decision = await decide(db, principal.user.id, Action.PLATFORM_ADMIN)
    if not decision.allowed:
        denied = denial(
            decision, user_id=principal.user.id, resource_type="platform", resource_id="platform"
        )
        raise APIError(403, "ROLE_REQUIRED", "Platform Admin role is required", denied=denied)
    request.state.actor_user_id = str(principal.user.id)
    return principal


def manages(membership: ProjectMembership | None) -> bool:
    """A Project Manager, or a Platform Admin, who has no membership."""
    return membership is None or membership.role_code == ProjectRole.MANAGER


def ensure_writable_project(project: Project) -> None:
    if project.archived_at is not None:
        raise APIError(409, "PROJECT_ARCHIVED", "Archived project is read-only")
