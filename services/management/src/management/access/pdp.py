"""The one policy decision point: who may do what, on which project.

Every permission check of a request asks `decide` and acts on its `Decision`; nothing else reads
memberships or platform roles to allow or refuse. A decision names the policy version that made
it, so an audited denial says which rules were applied.
"""

from dataclasses import dataclass
from enum import StrEnum
from uuid import UUID

from sqlalchemy import ColumnElement, and_, select
from sqlalchemy.ext.asyncio import AsyncSession

from management.core.roles import ProjectRole
from management.identity.models import Tenant, TenantMembership, User, UserPlatformRole
from management.projects.models import Project, ProjectMembership

POLICY_VERSION = "1"


class Action(StrEnum):
    PROJECT_READ = "project.read"
    PROJECT_CONTRIBUTE = "project.contribute"
    PROJECT_MANAGE = "project.manage"
    PLATFORM_ADMIN = "platform.admin"


#: The project roles each project action allows.
PROJECT_ROLES = {
    Action.PROJECT_READ: {ProjectRole.MANAGER, ProjectRole.RESEARCHER, ProjectRole.REVIEWER},
    Action.PROJECT_CONTRIBUTE: {ProjectRole.MANAGER, ProjectRole.RESEARCHER},
    Action.PROJECT_MANAGE: {ProjectRole.MANAGER},
}


@dataclass(frozen=True, slots=True)
class Decision:
    action: Action
    allowed: bool
    #: Why it was refused: `not_member` (the caller cannot know the project exists) or
    #: `role_required` (a member whose role does not allow the action), or `tenant_suspended`.
    reason: str | None = None
    membership: ProjectMembership | None = None
    policy_version: str = POLICY_VERSION


async def is_platform_admin(db: AsyncSession, user_id: UUID) -> bool:
    return await db.get(UserPlatformRole, user_id) is not None


async def is_tenant_admin(db: AsyncSession, user_id: UUID, tenant_id: UUID) -> bool:
    """An active `admin` membership of an active tenant. The Platform Admin role gives none."""
    return (
        await db.scalar(
            select(TenantMembership.id)
            .join(Tenant, Tenant.id == TenantMembership.tenant_id)
            .where(
                TenantMembership.tenant_id == tenant_id,
                TenantMembership.user_id == user_id,
                TenantMembership.role == "admin",
                TenantMembership.status == "active",
                Tenant.state == "active",
            )
        )
        is not None
    )


def _is_active_member(user_id: UUID, project_id: UUID) -> ColumnElement[bool]:
    return and_(
        ProjectMembership.project_id == project_id,
        ProjectMembership.user_id == user_id,
        ProjectMembership.status == "active",
    )


async def active_membership(
    db: AsyncSession, user_id: UUID, project_id: UUID
) -> ProjectMembership | None:
    return await db.scalar(
        select(ProjectMembership)
        .where(_is_active_member(user_id, project_id))
        .execution_options(populate_existing=True)
    )


async def decide(
    db: AsyncSession, user_id: UUID, action: Action, project_id: UUID | None = None
) -> Decision:
    if action == Action.PLATFORM_ADMIN:
        allowed = await is_platform_admin(db, user_id)
        return Decision(action, allowed, None if allowed else "role_required")
    # A project of another tenant does not exist for the caller; a suspended tenant acts on none.
    # One question for all of it: every request inside a project asks it.
    tenant_id, state, project_tenant_id, membership = (
        await db.execute(
            select(User.tenant_id, Tenant.state, Project.tenant_id, ProjectMembership)
            .join(Tenant, Tenant.id == User.tenant_id)
            .outerjoin(Project, Project.id == project_id)
            .outerjoin(ProjectMembership, _is_active_member(user_id, project_id))
            .where(User.id == user_id)
            .execution_options(populate_existing=True)
        )
    ).one()
    if project_tenant_id != tenant_id:
        return Decision(action, False, "not_member")
    if state != "active":
        return Decision(action, False, "tenant_suspended")
    # The Platform Admin role gives no right inside a project: an admin reads and acts on
    # project content only as a member, by the project role.
    if membership is None:
        return Decision(action, False, "not_member")
    if membership.role_code not in PROJECT_ROLES[action]:
        return Decision(action, False, "role_required", membership)
    return Decision(action, True, membership=membership)
