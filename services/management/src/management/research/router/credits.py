"""A project's budget account in credits: balance, held, charged, allocations, reopening."""

from datetime import UTC, datetime
from uuid import UUID, uuid4

from fastapi import APIRouter, Depends, Request
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from management.access.service import lock_project_scope, require_project_access
from management.audit.service import record_audit
from management.authority.models import ApprovalRequest
from management.authority.service import approved_many, digest_of, request_approval
from management.core.errors import APIError
from management.core.responses import ApiResponse, ok
from management.core.sessions import (
    Principal,
    as_utc,
    require_active_csrf,
    require_active_principal,
)
from management.db.outbox import emit
from management.db.session import get_db
from management.research import credits
from management.research.models import BudgetAllocation
from management.research.platform_settings import load_platform_settings, rate_card_version
from management.research.project_budget import open_hold_tokens

router = APIRouter(prefix="/projects/{project_id}/budget-account", tags=["credits"])


class AllocationIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    amount: int = Field(description="Credits to add (positive) or take off (negative) the cap.")
    reason: str | None = Field(default=None, max_length=2000)
    expires_at: datetime | None = Field(
        default=None,
        description="A budget exception: the raise holds until then; afterwards only what was "
        "spent under it stays in the cap. Raises only.",
    )


class AllocationItem(BaseModel):
    id: str
    amount: int
    state: str = Field(description="in_force, expired, requested, rejected or withdrawn.")
    expires_at: datetime | None
    reason: str | None
    approval_request_id: str | None
    created_by_user_id: str
    created_at: datetime


class AccountOut(BaseModel):
    unit: str = "credits"
    state: str = Field(description="open, frozen or closed.")
    cap: int | None = Field(description="Sum of the allocations in force; null means no cap.")
    charged: int
    held: int
    available: int | None = Field(description="Cap minus charged and held, never below 0.")
    over_cap: int = Field(description="What charged and held exceed the cap by, else 0.")
    rate_card_version: int
    credits_per_million_tokens: int
    allocations: list[AllocationItem]


def _allocation_state(row: BudgetAllocation, states: dict, proven: set) -> str:
    if row.approval_request_id is None:
        return "in_force"
    if row.approval_request_id in proven:
        ended = row.expires_at is not None and as_utc(row.expires_at) <= datetime.now(UTC)
        return "expired" if ended else "in_force"
    state = states.get(row.approval_request_id, "rejected")
    # An approved request without a receipt that proves it is not in force.
    return "requested" if state in ("in_review", "approved") else state


async def _account_out(db: AsyncSession, project_id: UUID) -> AccountOut:
    account = await credits.account(db, project_id)
    platform = await load_platform_settings(db)
    rate = platform.credits_per_million_tokens
    cap = await credits.cap(db, project_id)
    charged = await credits.charged(db, project_id)
    held = credits.credits_for(await open_hold_tokens(db, project_id), rate)
    spent = charged + held
    rows = list(
        await db.scalars(
            select(BudgetAllocation)
            .where(BudgetAllocation.project_id == project_id)
            .order_by(BudgetAllocation.created_at.desc())
        )
    )
    request_ids = [r.approval_request_id for r in rows if r.approval_request_id]
    states = dict(
        (
            await db.execute(
                select(ApprovalRequest.id, ApprovalRequest.state).where(
                    ApprovalRequest.id.in_(request_ids)
                )
            )
        ).all()
    )
    proven = await approved_many(db, request_ids)
    return AccountOut(
        state=account.state,
        cap=cap,
        charged=charged,
        held=held,
        available=None if cap is None else max(cap - spent, 0),
        over_cap=0 if cap is None else max(spent - cap, 0),
        rate_card_version=await rate_card_version(db),
        credits_per_million_tokens=rate,
        allocations=[
            AllocationItem(
                id=str(r.id),
                amount=r.amount,
                state=_allocation_state(r, states, proven),
                expires_at=r.expires_at,
                reason=r.reason,
                approval_request_id=str(r.approval_request_id) if r.approval_request_id else None,
                created_by_user_id=str(r.created_by_user_id),
                created_at=r.created_at,
            )
            for r in rows
        ],
    )


@router.get("", response_model=ApiResponse[AccountOut])
async def get_account(
    project_id: UUID,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[AccountOut]:
    await require_project_access(db, principal, project_id)
    return ok(await _account_out(db, project_id))


@router.post(
    "/allocations",
    response_model=ApiResponse[AccountOut],
    status_code=201,
    summary="Raise the cap (needs a resource approval) or lower it (at once)",
)
async def allocate(
    project_id: UUID,
    body: AllocationIn,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[AccountOut]:
    await lock_project_scope(db, project_id)
    # A raise waits for another person's approval; a lowering takes effect at once, so it is
    # the Project Manager's alone.
    await require_project_access(
        db, principal, project_id, contribute=True, manage=body.amount < 0, lock=True
    )
    if body.amount == 0:
        raise APIError(422, "VALIDATION_FAILED", "Give a non-zero amount")
    if body.expires_at is not None and (
        body.amount < 0 or as_utc(body.expires_at) <= datetime.now(UTC)
    ):
        raise APIError(
            422, "VALIDATION_FAILED", "A budget exception is a raise that ends in the future"
        )
    if body.amount < 0:
        cap = await credits.cap(db, project_id)
        if cap is None:
            raise APIError(
                409, "INVALID_STATE", "The project has no cap to lower", reason="M10.NO_CAP"
            )
        if cap + body.amount < 0:
            raise APIError(
                422,
                "VALIDATION_FAILED",
                f"The cap is {cap} credits: it can be lowered by at most that",
                reason="M10.CAP_BELOW_ZERO",
            )
    row_id, approval_id = uuid4(), None
    if body.amount > 0:
        # The receipt covers this amount and, for an exception, this end: nothing wider.
        scope = {"project_id": str(project_id), "amount": body.amount}
        if body.expires_at is not None:
            scope["expires_at"] = as_utc(body.expires_at).isoformat()
        approval = await request_approval(
            db,
            project_id=project_id,
            kind="resource",
            subject_type="budget_allocation",
            subject_id=str(row_id),
            subject_digest=digest_of(scope),
            requested_by_user_id=principal.user.id,
            idempotency_key=f"allocation:{row_id}",
            summary={"unit": "credits", **scope},
        )
        approval_id = approval.id
    db.add(
        BudgetAllocation(
            id=row_id,
            project_id=project_id,
            amount=body.amount,
            reason=body.reason,
            expires_at=as_utc(body.expires_at) if body.expires_at else None,
            approval_request_id=approval_id,
            created_by_user_id=principal.user.id,
        )
    )
    record_audit(
        db,
        actor_user_id=principal.user.id,
        action="budget.allocation_requested" if approval_id else "budget.allocation_lowered",
        resource_type="budget_allocation",
        resource_id=row_id,
        project_id=project_id,
        request_id=getattr(request.state, "request_id", None),
        details={"amount": body.amount},
    )
    emit(db, "AllocationChanged", "budget_allocation", row_id, project_id=project_id,
         amount=body.amount, state="requested" if approval_id else "in_force")  # fmt: skip
    await db.flush()
    return ok(await _account_out(db, project_id))


@router.post(
    "/reopen",
    response_model=ApiResponse[AccountOut],
    summary="Reopen a frozen account once charged and held credits are within the cap",
)
async def reopen(
    project_id: UUID,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[AccountOut]:
    await lock_project_scope(db, project_id)
    await require_project_access(db, principal, project_id, manage=True, lock=True)
    account = await credits.account(db, project_id, lock=True)
    if account.state != "frozen":
        raise APIError(409, "INVALID_STATE", "The account is not frozen")
    out = await _account_out(db, project_id)
    if out.over_cap > 0:
        raise APIError(
            409, "INVALID_STATE", "Spend is still over the cap: raise the cap before reopening"
        )
    account.state, account.frozen_at = "open", None
    record_audit(
        db,
        actor_user_id=principal.user.id,
        action="budget.account_reopened",
        resource_type="budget_account",
        resource_id=project_id,
        project_id=project_id,
        request_id=getattr(request.state, "request_id", None),
        details={},
    )
    emit(db, "BudgetAccountReopened", "budget_account", project_id, project_id=project_id)
    await db.flush()
    return ok(await _account_out(db, project_id))
