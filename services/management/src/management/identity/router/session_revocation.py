"""Emergency sign-out: revoke every session of one user, or of everyone in a tenant."""

from datetime import UTC, datetime
from uuid import UUID

from fastapi import APIRouter, Depends, Request
from pydantic import BaseModel
from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession

from management.access.pdp import is_platform_admin, is_tenant_admin
from management.audit.service import record_audit
from management.core.errors import APIError
from management.core.responses import ApiResponse, ok
from management.core.sessions import Principal, require_active_csrf, require_active_principal
from management.db.outbox import emit
from management.db.session import get_db
from management.identity.models import AuthSession, Tenant, User, UserPlatformRole

router = APIRouter(prefix="/admin", tags=["sessions"])


class Revoked(BaseModel):
    sessions: int


async def _may_revoke(db: AsyncSession, principal: Principal, tenant_id: UUID | None) -> bool:
    """The Platform Operator signs anyone out (True); a Tenant Admin only the people of their
    tenant who are not Platform Admins (False), and another tenant does not exist for them.
    Checked before anything is looked up."""
    if await is_platform_admin(db, principal.user.id):
        return True
    if not await is_tenant_admin(db, principal.user.id, principal.user.tenant_id):
        raise APIError(403, "ROLE_REQUIRED", "Platform Admin or Tenant Admin role is required")
    if tenant_id != principal.user.tenant_id:
        raise APIError(404, "NOT_FOUND", "Not found")
    return False


async def _revoke(db: AsyncSession, users) -> int:
    now = datetime.now(UTC)
    ids = list(
        await db.scalars(
            select(AuthSession.id).where(
                AuthSession.user_id.in_(users), AuthSession.revoked_at.is_(None)
            )
        )
    )
    if ids:
        await db.execute(update(AuthSession).where(AuthSession.id.in_(ids)).values(revoked_at=now))
    for session_id in ids:
        emit(db, "SessionRevoked", "auth_session", session_id, reason="emergency")
    return len(ids)


@router.post(
    "/users/{user_id}/sessions/revoke",
    response_model=ApiResponse[Revoked],
    dependencies=[Depends(require_active_csrf)],
    summary="Sign a user out everywhere at once",
)
async def revoke_user_sessions(
    user_id: UUID,
    request: Request,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[Revoked]:
    target = await db.get(User, user_id)
    operator = await _may_revoke(db, principal, target.tenant_id if target else None)
    if target is None:
        raise APIError(404, "NOT_FOUND", "User was not found")
    if not operator and await is_platform_admin(db, target.id):
        raise APIError(403, "ROLE_REQUIRED", "Only a Platform Admin signs out a Platform Admin")
    count = await _revoke(db, [user_id])
    record_audit(
        db,
        actor_user_id=principal.user.id,
        action="sessions.revoked",
        resource_type="user",
        resource_id=user_id,
        request_id=getattr(request.state, "request_id", None),
        details={"sessions": count},
    )
    return ok(Revoked(sessions=count))


@router.post(
    "/tenants/{tenant_id}/sessions/revoke",
    response_model=ApiResponse[Revoked],
    dependencies=[Depends(require_active_csrf)],
    summary="Sign everyone of a tenant out at once, except the caller",
)
async def revoke_tenant_sessions(
    tenant_id: UUID,
    request: Request,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[Revoked]:
    operator = await _may_revoke(db, principal, tenant_id)
    if await db.get(Tenant, tenant_id) is None:
        raise APIError(404, "NOT_FOUND", "Tenant was not found")
    users = select(User.id).where(User.tenant_id == tenant_id, User.id != principal.user.id)
    if not operator:  # a Tenant Admin signs out no Platform Admin
        users = users.where(User.id.not_in(select(UserPlatformRole.user_id)))
    count = await _revoke(db, users)
    record_audit(
        db,
        actor_user_id=principal.user.id,
        action="sessions.revoked",
        resource_type="tenant",
        resource_id=tenant_id,
        request_id=getattr(request.state, "request_id", None),
        details={"sessions": count},
    )
    return ok(Revoked(sessions=count))
