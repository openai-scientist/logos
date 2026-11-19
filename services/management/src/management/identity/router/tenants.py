"""Tenants: the Platform Operator creates organisations and suspends or reactivates them."""

from datetime import datetime
from typing import Literal
from uuid import UUID

from fastapi import APIRouter, Depends, Request
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from management.access.service import require_platform_admin
from management.audit.service import record_audit
from management.core.errors import APIError
from management.core.responses import ApiResponse, ok
from management.core.sessions import Principal, require_active_csrf
from management.db.outbox import emit
from management.db.session import get_db
from management.identity.models import Tenant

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
    tenant = await db.get(Tenant, tenant_id, with_for_update=True)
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
