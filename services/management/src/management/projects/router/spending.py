"""A project's model token usage for the Workspace screen."""

import math
from datetime import UTC, datetime, timedelta
from uuid import UUID

from fastapi import APIRouter, Depends, Query, Request
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from management.access.service import ensure_writable_project, manages, require_project_access
from management.audit.models import AuditEvent
from management.audit.service import record_audit
from management.core.clock import as_utc
from management.core.errors import APIError
from management.core.responses import ApiResponse, ErrorResponse, ok
from management.core.roles import ProjectRole
from management.core.sessions import Principal, require_active_csrf, require_active_principal
from management.db.session import get_db
from management.notifications.service import notify_project_members
from management.projects.schemas.spending import SpendingUsage, TokenAllowance, TokenRequest
from management.projects.settings_service import get_snapshot
from management.projects.spending_service import read_allowance, read_usage

TOKENS_REQUESTED = "project.tokens_requested"
#: One member asks the Project Managers for more tokens at most this often.
ASK_AGAIN_AFTER = timedelta(hours=8)

router = APIRouter(prefix="/projects", tags=["project-spending"])


@router.get(
    "/{project_id}/spending/usage",
    response_model=ApiResponse[SpendingUsage],
    response_model_by_alias=True,
    summary="Model token usage for one month",
    description=(
        "For the Project Manager and Platform Admins, also on archived projects. The month "
        "follows the project's timezone. Usage is counted in tokens (input plus output). "
        "`coverage` says whether every token of the month is counted: months before the "
        "ledger began are `unavailable`, and the month it began is `partial`; then the "
        "budget status is `unknown` rather than a guess. `budget` is given for the current "
        "month only."
    ),
    responses={
        403: {"model": ErrorResponse, "description": "Project Manager role is required"},
        404: {"model": ErrorResponse, "description": "The project does not exist or is not yours"},
        422: {"model": ErrorResponse, "description": "A future month (INVALID_TIME_RANGE)"},
    },
)
async def read_spending_usage(
    project_id: UUID,
    month: str | None = Query(
        default=None, pattern=r"^\d{4}-(0[1-9]|1[0-2])$", description="YYYY-MM; default now"
    ),
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[SpendingUsage]:
    project, _ = await require_project_access(db, principal, project_id, manage=True)
    return ok(await read_usage(db, project.id, month))


@router.get(
    "/{project_id}/spending/allowance",
    response_model=ApiResponse[TokenAllowance],
    summary="How many tokens are left this month",
    description=(
        "For every member. Only the project's total against its limit: which models were used "
        "stays with the Project Manager (`/spending/usage`)."
    ),
    responses={
        404: {"model": ErrorResponse, "description": "The project does not exist or is not yours"},
    },
)
async def read_token_allowance(
    project_id: UUID,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[TokenAllowance]:
    project, _ = await require_project_access(db, principal, project_id)
    return ok(await read_allowance(db, project.id))


@router.post(
    "/{project_id}/spending/requests",
    response_model=ApiResponse[None],
    status_code=201,
    summary="Ask the Project Managers for a higher monthly token limit",
    description=(
        "For a member who does not manage the project: the Project Managers get a notice with "
        "the message. Nothing changes until one of them raises the limit. One member can ask "
        "once every 8 hours."
    ),
    responses={
        404: {"model": ErrorResponse, "description": "The project does not exist or is not yours"},
        409: {
            "model": ErrorResponse,
            "description": "You manage the project (CAN_CHANGE_LIMIT), or it has no limit "
            "(NO_TOKEN_LIMIT)",
        },
        429: {"model": ErrorResponse, "description": "You asked a while ago (ALREADY_ASKED)"},
    },
)
async def request_tokens(
    project_id: UUID,
    body: TokenRequest,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[None]:
    project, membership = await require_project_access(db, principal, project_id, lock=True)
    ensure_writable_project(project)
    if manages(membership):
        raise APIError(
            409, "CAN_CHANGE_LIMIT", "You can raise the limit yourself in Settings → Spending."
        )
    if not (await get_snapshot(db, project_id)).sections["spending"]["capped"]:
        raise APIError(409, "NO_TOKEN_LIMIT", "This project has no monthly token limit.")
    now = datetime.now(UTC)
    asked = await db.scalar(
        select(func.max(AuditEvent.created_at)).where(
            AuditEvent.project_id == project_id,
            AuditEvent.actor_user_id == principal.user.id,
            AuditEvent.action == TOKENS_REQUESTED,
        )
    )
    if asked is not None and (left := as_utc(asked) + ASK_AGAIN_AFTER - now) > timedelta(0):
        raise APIError(
            429,
            "ALREADY_ASKED",
            "You already asked the Project Manager for more tokens. Give them time to answer.",
            retry_after=math.ceil(left.total_seconds()),
        )
    record_audit(
        db,
        actor_user_id=principal.user.id,
        action=TOKENS_REQUESTED,
        resource_type="project",
        resource_id=project_id,
        project_id=project_id,
        request_id=getattr(request.state, "request_id", None),
    )
    await notify_project_members(
        db,
        project_id,
        "tokens_requested",
        actor_user_id=principal.user.id,
        roles=(ProjectRole.MANAGER,),
        note=body.message or None,
    )
    return ok(None, "Request sent")
