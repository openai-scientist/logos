"""A Platform Admin gives a project a new owner when its own cannot do it any more.

It moves who runs the project and nothing else: the admin still reads none of its content, and
cannot choose themselves."""

from uuid import UUID

from fastapi import APIRouter, Depends, Request
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from management.access.service import (
    get_project,
    lock_project_scope,
    lock_user,
    require_platform_admin,
)
from management.audit.service import record_audit
from management.core.errors import APIError
from management.core.responses import ApiResponse, ErrorResponse, ok
from management.core.roles import ProjectRole
from management.core.sessions import Principal, ensure_recent_auth, require_active_csrf
from management.db.session import get_db
from management.identity.models import UserStatus
from management.notifications.service import drop_invitation_notices, notify_project_members
from management.projects.models import ProjectMembership
from management.projects.schemas.projects import AdminOwnerChange

router = APIRouter(prefix="/admin/projects", tags=["projects"])


@router.post(
    "/{project_id}/owner",
    response_model=ApiResponse[None],
    summary="Give a project a new owner",
    description=(
        "Platform Admin only, for a project whose owner left. The chosen person becomes its owner "
        "and a Project Manager, joining the project when they are not in it. The former owner "
        "keeps their role, so the account can then be suspended. Works on an archived project."
    ),
    responses={
        403: {"model": ErrorResponse, "description": "Not a Platform Admin, or CANNOT_CHOOSE_SELF"},
        404: {"model": ErrorResponse, "description": "No such project, or no such user for it"},
        409: {"model": ErrorResponse, "description": "The person cannot own the project"},
    },
)
async def give_project_owner(
    project_id: UUID,
    body: AdminOwnerChange,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    _: Principal = Depends(require_platform_admin),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[None]:
    ensure_recent_auth(request, principal)
    if body.user_id == principal.user.id:
        raise APIError(
            403,
            "CANNOT_CHOOSE_SELF",
            "You can't make yourself the owner: an admin does not open a project's content.",
        )
    # The order every other change takes: the project's scope, the user, then the project.
    await lock_project_scope(db, project_id)
    person = await lock_user(db, body.user_id)
    project = await get_project(db, project_id, lock=True)
    if person.tenant_id != project.tenant_id:
        raise APIError(404, "NOT_FOUND", "User was not found")
    if person.status != UserStatus.ACTIVE:
        raise APIError(409, "USER_SUSPENDED", "A suspended user cannot own a project")
    if person.email_verified_at is None:
        raise APIError(409, "EMAIL_NOT_VERIFIED", "This user must sign in once first")
    if project.owner_user_id == person.id:
        raise APIError(409, "ALREADY_OWNER", "This person already owns the project")

    membership = await db.scalar(
        select(ProjectMembership)
        .where(
            ProjectMembership.project_id == project_id,
            ProjectMembership.user_id == person.id,
            ProjectMembership.status.in_(("active", "invited")),
        )
        .with_for_update()
    )
    joined = membership is None or membership.status == "invited"
    before = None if membership is None or joined else membership.role_code
    if membership is None:
        membership = ProjectMembership(
            project_id=project_id, user_id=person.id, created_by_user_id=principal.user.id
        )
        db.add(membership)
    membership.role_code = ProjectRole.MANAGER
    membership.status = "active"
    former = project.owner_user_id
    project.owner_user_id = person.id
    await db.flush()
    if joined:
        await drop_invitation_notices(db, person.id, project_id, joined=True)
    record_audit(
        db,
        actor_user_id=principal.user.id,
        action="project.owner_assigned",
        resource_type="project",
        resource_id=project_id,
        project_id=project_id,
        request_id=getattr(request.state, "request_id", None),
        details={
            "from_user_id": str(former),
            "to_user_id": str(person.id),
            "to_previous_role": before,
        },
    )
    if joined or before != ProjectRole.MANAGER:
        await notify_project_members(
            db,
            project_id,
            "added_to_project" if joined else "member_role_changed",
            actor_user_id=principal.user.id,
            only_user_id=person.id,
        )
    return ok(None, "Project owner changed")
