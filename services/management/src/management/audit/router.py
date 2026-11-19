from dataclasses import asdict
from datetime import datetime
from uuid import UUID

from fastapi import APIRouter, Depends, Query, Request
from pydantic import BaseModel, Field
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from management.audit.chain import open_incident_if_broken, verify_chain
from management.audit.models import AuditEvent
from management.audit.projection import AuditItem, audit_items
from management.core.errors import APIError
from management.core.responses import ApiResponse, ok, paginated
from management.core.roles import ProjectRole
from management.core.sessions import Principal, require_active_principal
from management.db.session import get_db
from management.identity.models import UserPlatformRole
from management.projects.models import ProjectMembership

router = APIRouter(prefix="/audit", tags=["audit"])


@router.get("", response_model=ApiResponse[list[AuditItem]])
async def list_audit_events(
    project_id: UUID | None = None,
    action: str | None = Query(default=None, min_length=1, max_length=120),
    resource_type: str | None = Query(default=None, min_length=1, max_length=80),
    actor_user_id: UUID | None = None,
    from_time: datetime | None = Query(
        default=None,
        alias="from",
        description="Inclusive lower bound in ISO-8601 format with a timezone offset",
    ),
    to_time: datetime | None = Query(
        default=None,
        alias="to",
        description="Inclusive upper bound in ISO-8601 format with a timezone offset",
    ),
    limit: int = Query(default=50, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db),
) -> ApiResponse[list[AuditItem]]:
    if any(value is not None and value.utcoffset() is None for value in (from_time, to_time)):
        raise APIError(422, "TIMEZONE_REQUIRED", "Audit time filters must include a timezone")
    if from_time is not None and to_time is not None and from_time > to_time:
        raise APIError(422, "INVALID_TIME_RANGE", "The 'from' filter must not be after 'to'")
    if action is not None and not action.strip():
        raise APIError(422, "INVALID_AUDIT_ACTION", "Audit action cannot contain only whitespace")

    is_platform_admin = await db.get(UserPlatformRole, principal.user.id) is not None
    query = select(AuditEvent)
    if project_id is None:
        if not is_platform_admin:
            raise APIError(404, "NOT_FOUND", "Audit scope was not found")
    else:
        is_project_manager = await db.scalar(
            select(ProjectMembership.id).where(
                ProjectMembership.project_id == project_id,
                ProjectMembership.user_id == principal.user.id,
                ProjectMembership.status == "active",
                ProjectMembership.role_code == ProjectRole.MANAGER,
            )
        )
        if not is_platform_admin and not is_project_manager:
            raise APIError(404, "NOT_FOUND", "Audit scope was not found")
        query = query.where(AuditEvent.project_id == project_id)
    if action is not None:
        query = query.where(AuditEvent.action == action.strip())
    if resource_type is not None:
        query = query.where(AuditEvent.resource_type == resource_type)
    if actor_user_id is not None:
        query = query.where(AuditEvent.actor_user_id == actor_user_id)
    if from_time is not None:
        query = query.where(AuditEvent.created_at >= from_time)
    if to_time is not None:
        query = query.where(AuditEvent.created_at <= to_time)
    total = int(await db.scalar(select(func.count()).select_from(query.subquery())) or 0)
    rows = (
        await db.scalars(
            query.order_by(AuditEvent.created_at.desc(), AuditEvent.id.desc())
            .limit(limit)
            .offset(offset)
        )
    ).all()
    return paginated(
        await audit_items(db, rows),
        total=total,
        limit=limit,
        offset=offset,
    )


class IntegrityRange(BaseModel):
    state: str = Field(description="verified, chained, unproven or broken")
    seq_from: int | None
    seq_to: int | None
    rows: int
    reason: str | None


class IntegrityReportOut(BaseModel):
    chain: str
    checked_at: datetime
    intact: bool
    redacted_rows: int
    ranges: list[IntegrityRange]


@router.get(
    "/integrity",
    response_model=ApiResponse[IntegrityReportOut],
    summary="Check the audit chain",
    description=(
        "Recomputes the audit hash chain and its checkpoints. Each range is `verified` (chained "
        "and sealed by a valid checkpoint), `chained` (hashes hold, not sealed yet), `unproven` "
        "(written before the chain existed) or `broken`. A broken range opens an incident. "
        "Platform Admin only; anyone else gets 404."
    ),
)
async def audit_integrity(
    request: Request,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db),
) -> ApiResponse[IntegrityReportOut]:
    if await db.get(UserPlatformRole, principal.user.id) is None:
        raise APIError(404, "NOT_FOUND", "Audit scope was not found")
    secret = request.app.state.settings.audit_checkpoint_key
    report = await verify_chain(db, key=secret.get_secret_value() if secret else None)
    await open_incident_if_broken(db, report)
    return ok(
        IntegrityReportOut(
            chain=report.chain,
            checked_at=report.checked_at,
            intact=report.intact,
            redacted_rows=report.redacted_rows,
            ranges=[IntegrityRange(**asdict(item)) for item in report.ranges],
        )
    )
