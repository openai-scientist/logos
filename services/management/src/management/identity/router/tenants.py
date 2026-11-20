"""Tenants: the Platform Operator creates organisations and suspends or reactivates them; a
Tenant Admin manages the members of their own."""

from datetime import UTC, datetime
from typing import Literal
from uuid import UUID

from fastapi import APIRouter, Depends, Request
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import and_, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from management.access.pdp import is_platform_admin, is_tenant_admin
from management.access.service import lock_user, require_platform_admin
from management.audit.service import record_audit
from management.core.errors import APIError
from management.core.responses import ApiResponse, ok
from management.core.sessions import (
    Principal,
    ensure_recent_auth,
    normalize_email,
    require_active_csrf,
    require_active_principal,
)
from management.db.outbox import emit
from management.db.session import get_db
from management.identity.models import (
    DEFAULT_TENANT_ID,
    Tenant,
    TenantMembership,
    User,
    UserStatus,
)
from management.projects.models import ProjectMembership

router = APIRouter(prefix="/admin/tenants", tags=["tenants"])


class TenantIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1, max_length=160)
    data_region: str = Field(default="default", min_length=1, max_length=40)


class TenantItem(BaseModel):
    id: str
    name: str
    data_region: str
    state: Literal["active", "suspended"]
    created_at: datetime


def _item(tenant: Tenant) -> TenantItem:
    return TenantItem(
        id=str(tenant.id),
        name=tenant.name,
        data_region=tenant.data_region,
        state=tenant.state,
        created_at=tenant.created_at,
    )


@router.get("", response_model=ApiResponse[list[TenantItem]])
async def list_tenants(
    principal: Principal = Depends(require_platform_admin),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[list[TenantItem]]:
    return ok([_item(t) for t in await db.scalars(select(Tenant).order_by(Tenant.created_at))])


@router.post(
    "",
    response_model=ApiResponse[TenantItem],
    status_code=201,
    dependencies=[Depends(require_active_csrf)],
)
async def create_tenant(
    body: TenantIn,
    request: Request,
    principal: Principal = Depends(require_platform_admin),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[TenantItem]:
    name = body.name.strip()
    if await db.scalar(select(Tenant.id).where(func.lower(Tenant.name) == name.lower())):
        raise APIError(409, "CONFLICT", "A tenant with this name exists")
    tenant = Tenant(name=name, data_region=body.data_region, created_by_user_id=principal.user.id)
    db.add(tenant)
    await db.flush()
    record_audit(
        db,
        actor_user_id=principal.user.id,
        action="tenant.created",
        resource_type="tenant",
        resource_id=tenant.id,
        request_id=getattr(request.state, "request_id", None),
        details={"name": name, "data_region": body.data_region},
    )
    return ok(_item(tenant), "Tenant created")


@router.post(
    "/{tenant_id}/{change}",
    response_model=ApiResponse[TenantItem],
    dependencies=[Depends(require_active_csrf)],
    summary="Suspend a tenant (its members act on no project) or reactivate it",
)
async def change_tenant(
    tenant_id: UUID,
    change: Literal["suspend", "reactivate"],
    request: Request,
    principal: Principal = Depends(require_platform_admin),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[TenantItem]:
    ensure_recent_auth(request, principal)
    tenant = await db.get(Tenant, tenant_id, with_for_update={"key_share": True})
    if tenant is None:
        raise APIError(404, "NOT_FOUND", "Tenant was not found")
    state = "suspended" if change == "suspend" else "active"
    if tenant.state == state:
        raise APIError(409, "INVALID_STATE", f"The tenant is already {state}")
    if state == "suspended" and tenant.id == principal.user.tenant_id:
        raise APIError(409, "INVALID_STATE", "You cannot suspend your own tenant")
    tenant.state = state
    record_audit(
        db,
        actor_user_id=principal.user.id,
        action=f"tenant.{state}",
        resource_type="tenant",
        resource_id=tenant.id,
        request_id=getattr(request.state, "request_id", None),
        details={"name": tenant.name},
    )
    emit(db, "TenantChanged", "tenant", tenant.id, state=state)
    await db.flush()
    return ok(_item(tenant))


# Tenant members: the people of one organisation and their tenant role. A Tenant Admin manages
# them in their own tenant; the Platform Operator only names the first Tenant Admin of a tenant
# that has none. Reading research content never follows from either role.
members_router = APIRouter(prefix="/tenants/{tenant_id}/members", tags=["tenants"])

TenantRole = Literal["admin", "member"]


class MemberIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    email: str = Field(min_length=3, max_length=320)
    role: TenantRole = "member"


class RoleIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    role: TenantRole


class MemberItem(BaseModel):
    user_id: str
    email: str
    display_name: str | None
    role: TenantRole
    #: When the person got their current tenant role; empty for a member never granted one.
    since: datetime | None


async def _active(db: AsyncSession, tenant_id: UUID, user_id: UUID) -> TenantMembership | None:
    return await db.scalar(
        select(TenantMembership).where(
            TenantMembership.tenant_id == tenant_id,
            TenantMembership.user_id == user_id,
            TenantMembership.status == "active",
        )
    )


async def _admin_count(db: AsyncSession, tenant_id: UUID) -> int:
    return int(
        await db.scalar(
            select(func.count())
            .select_from(TenantMembership)
            .join(User, User.id == TenantMembership.user_id)
            .where(
                TenantMembership.tenant_id == tenant_id,
                TenantMembership.role == "admin",
                TenantMembership.status == "active",
                User.status == UserStatus.ACTIVE,
            )
        )
        or 0
    )


async def _tenant_for(
    db: AsyncSession, principal: Principal, tenant_id: UUID, *, operator_may: bool = False
) -> Tenant:
    """The tenant, locked, when the caller manages its members: its Tenant Admin, or the
    Platform Operator where `operator_may` (it moves a person in, or names the first Tenant
    Admin of a tenant that has none)."""
    if tenant_id == principal.user.tenant_id and await is_tenant_admin(
        db, principal.user.id, tenant_id
    ):
        return await db.get(Tenant, tenant_id, with_for_update={"key_share": True})
    if await is_platform_admin(db, principal.user.id):
        tenant = await db.get(Tenant, tenant_id, with_for_update={"key_share": True})
        if tenant is None:
            raise APIError(404, "NOT_FOUND", "Tenant was not found")
        if operator_may:
            return tenant
    raise APIError(403, "ROLE_REQUIRED", "Tenant Admin role is required")


def _member(user: User, row: TenantMembership | None) -> MemberItem:
    return MemberItem(
        user_id=str(user.id),
        email=user.email,
        display_name=user.display_name,
        role=row.role if row else "member",
        since=row.created_at if row else None,
    )


def _changed(db, request, principal, row: TenantMembership, action: str, **details) -> None:
    emit(
        db,
        "MembershipChanged",
        "tenant_membership",
        row.id,
        tenant_id=row.tenant_id,
        user_id=row.user_id,
        role=row.role,
        status=row.status,
    )
    record_audit(
        db,
        actor_user_id=principal.user.id,
        action=action,
        resource_type="tenant_membership",
        resource_id=row.id,
        request_id=getattr(request.state, "request_id", None),
        details={"tenant_id": str(row.tenant_id), "user_id": str(row.user_id), **details},
    )


@members_router.get("", response_model=ApiResponse[list[MemberItem]])
async def list_members(
    tenant_id: UUID,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[list[MemberItem]]:
    """The people of the tenant with their tenant role. Tenant Admin of this tenant only."""
    if tenant_id != principal.user.tenant_id or not await is_tenant_admin(
        db, principal.user.id, tenant_id
    ):
        raise APIError(403, "ROLE_REQUIRED", "Tenant Admin role is required")
    rows = await db.execute(
        select(User, TenantMembership)
        .outerjoin(
            TenantMembership,
            and_(TenantMembership.user_id == User.id, TenantMembership.status == "active"),
        )
        .where(User.tenant_id == tenant_id)
        .order_by(User.email_normalized)
    )
    return ok([_member(user, row) for user, row in rows.all()])


@members_router.post(
    "",
    response_model=ApiResponse[MemberItem],
    status_code=201,
    dependencies=[Depends(require_active_csrf)],
    summary="Add a person with an account to the tenant, with a tenant role",
)
async def add_member(
    tenant_id: UUID,
    body: MemberIn,
    request: Request,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[MemberItem]:
    """A Tenant Admin adds people of their tenant. The operator also moves someone of the
    default tenant in, only while they belong to no project and hold no tenant role there, and
    names a tenant's first Tenant Admin; later admins are the Tenant Admins' to name."""
    ensure_recent_auth(request, principal)
    first_admin = body.role == "admin" and await _admin_count(db, tenant_id) == 0
    await _tenant_for(db, principal, tenant_id, operator_may=body.role == "member" or first_admin)
    user_id = await db.scalar(
        select(User.id).where(User.email_normalized == normalize_email(body.email))
    )
    user = await lock_user(db, user_id) if user_id is not None else None
    operator = await is_platform_admin(db, principal.user.id)
    # A Tenant Admin sees only their tenant: an account elsewhere answers as one that does not
    # exist. Only the operator moves a person out of the default tenant.
    if user is None or (user.tenant_id != tenant_id and not operator):
        raise APIError(404, "NOT_FOUND", "No account of this tenant has this email")
    if user.tenant_id != tenant_id:
        attached = await db.scalar(
            select(ProjectMembership.id)
            .where(
                ProjectMembership.user_id == user.id,
                ProjectMembership.status.in_(("active", "invited")),
            )
            .limit(1)
        )
        if (
            user.tenant_id != DEFAULT_TENANT_ID
            or attached is not None
            or await _active(db, user.tenant_id, user.id) is not None
            or await is_platform_admin(db, user.id)
        ):
            raise APIError(
                409, "CONFLICT", "This person belongs to another organisation or its projects"
            )
        user.tenant_id = tenant_id
    if await _active(db, tenant_id, user.id) is not None:
        raise APIError(409, "CONFLICT", "This person is a member already; change their role")
    row = TenantMembership(
        tenant_id=tenant_id, user_id=user.id, role=body.role, granted_by_user_id=principal.user.id
    )
    db.add(row)
    await db.flush()
    _changed(db, request, principal, row, "tenant_member.added", role=body.role)
    return ok(_member(user, row), "Member added")


@members_router.put(
    "/{user_id}/role",
    response_model=ApiResponse[MemberItem],
    dependencies=[Depends(require_active_csrf)],
    summary="Grant or remove the Tenant Admin role of a person of the tenant",
)
async def set_member_role(
    tenant_id: UUID,
    user_id: UUID,
    body: RoleIn,
    request: Request,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[MemberItem]:
    """The tenant keeps at least one Tenant Admin. The old row ends and a new one starts, so the
    history of who held the role stays."""
    ensure_recent_auth(request, principal)
    await _tenant_for(db, principal, tenant_id)
    user = await lock_user(db, user_id)
    if user.tenant_id != tenant_id:
        raise APIError(404, "NOT_FOUND", "User was not found")
    if await is_platform_admin(db, user.id) and not await is_platform_admin(db, principal.user.id):
        raise APIError(403, "ROLE_REQUIRED", "Only a Platform Admin changes a Platform Admin")
    current = await _active(db, tenant_id, user.id)
    if (current.role if current else "member") == body.role:
        return ok(_member(user, current))
    if current is not None and current.role == "admin" and await _admin_count(db, tenant_id) <= 1:
        raise APIError(409, "CONFLICT", "The tenant must keep a Tenant Admin")
    if current is not None:
        current.status, current.ended_at = "ended", datetime.now(UTC)
        await db.flush()
    row = TenantMembership(
        tenant_id=tenant_id, user_id=user.id, role=body.role, granted_by_user_id=principal.user.id
    )
    db.add(row)
    await db.flush()
    _changed(db, request, principal, row, "tenant_member.role_changed", role=body.role)
    return ok(_member(user, row))
