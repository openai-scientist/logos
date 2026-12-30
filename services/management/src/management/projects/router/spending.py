"""A project's model token usage for the Workspace screen."""

from uuid import UUID

from fastapi import APIRouter, Depends, Query, Request
from sqlalchemy.ext.asyncio import AsyncSession

from management.access.service import ensure_writable_project, manages, require_project_access
from management.core.errors import APIError
from management.core.responses import ApiResponse, ErrorResponse, ok
from management.core.sessions import Principal, require_active_csrf, require_active_principal
from management.core.urls import api_prefix
from management.db.session import get_db
from management.projects import token_requests
from management.projects.schemas.spending import (
    SpendingUsage,
    TokenAllowance,
    TokenRequest,
    TokenRequestDecision,
    TokenRequestItem,
)
from management.projects.service import _manage_project
from management.projects.spending_service import read_allowance, read_usage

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
        "month only. `by_member` says who used the tokens."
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
    prefix: str = Depends(api_prefix),
) -> ApiResponse[SpendingUsage]:
    project, _ = await require_project_access(db, principal, project_id, manage=True)
    return ok(await read_usage(db, project.id, month, prefix=prefix))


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
        "the message, and it waits in their inbox until one of them answers or the month ends. "
        "One member can ask once every 8 hours, unless the last request was granted."
    ),
    responses={
        404: {"model": ErrorResponse, "description": "The project does not exist or is not yours"},
        409: {"model": ErrorResponse, "description": "You manage the project (CAN_CHANGE_LIMIT)"},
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
    await token_requests.ask(
        db, project_id, principal.user.id, body.message, getattr(request.state, "request_id", None)
    )
    return ok(None, "Request sent")


@router.get(
    "/{project_id}/spending/requests",
    response_model=ApiResponse[list[TokenRequestItem]],
    summary="The requests for a higher monthly token limit, the latest first",
    description="All of them for a Project Manager; for another member, their own.",
    responses={
        404: {"model": ErrorResponse, "description": "The project does not exist or is not yours"},
    },
)
async def list_token_requests(
    project_id: UUID,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[list[TokenRequestItem]]:
    _, membership = await require_project_access(db, principal, project_id)
    own = None if manages(membership) else principal.user.id
    return ok(await token_requests.listed(db, project_id, only_user_id=own))


@router.post(
    "/{project_id}/spending/requests/{token_request_id}/decision",
    response_model=ApiResponse[None],
    summary="Raise the limit, or turn the request down with a reason",
    description=(
        "Raising the limit answers every open request of the project, as raising it in the "
        "settings does. Who asked is told the answer."
    ),
    responses={
        403: {"model": ErrorResponse, "description": "Project Manager role is required"},
        404: {"model": ErrorResponse, "description": "The project does not exist or is not yours"},
        409: {"model": ErrorResponse, "description": "It was answered already (NOT_WAITING)"},
        422: {
            "model": ErrorResponse,
            "description": "No higher limit (LIMIT_NOT_RAISED), one above the administrator's "
            "ceiling (ABOVE_TOKEN_CEILING) or no reason (REASON_REQUIRED)",
        },
    },
)
async def decide_token_request(
    project_id: UUID,
    token_request_id: UUID,
    body: TokenRequestDecision,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[None]:
    project, _ = await _manage_project(db, principal, project_id)
    ensure_writable_project(project)
    await token_requests.decide(
        db,
        project_id,
        token_request_id,
        approve=body.decision == "approve",
        token_limit=body.token_limit,
        reason=body.reason,
        by=principal.user.id,
        request_id=getattr(request.state, "request_id", None),
    )
    return ok(None, "Request answered")
