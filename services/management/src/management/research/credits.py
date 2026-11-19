"""A project's budget account in credits: its cap, what was charged, what is held.

Every cost ledger row carries the credits it cost under the rate card in force when it was
written (`credits_per_million_tokens`, versioned with the Platform settings). The cap is the sum
of the project's allocations: a lowering applies at once, a raise only once a Project Manager
other than the one who asked approves its `resource` request. Usage that arrives after the cap
was reached is still recorded in full; the account then freezes and holds no more until a
manager reopens it within the cap.
"""

from datetime import UTC, datetime
from uuid import UUID

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from management.authority.models import ApprovalRequest
from management.core.errors import APIError
from management.db.outbox import emit
from management.research.models import BudgetAccount, BudgetAllocation, CostEntry


def credits_for(tokens: int, credits_per_million: int) -> int:
    """Whole credits, rounded up: a part of a credit is charged as one (integers only)."""
    return -(-tokens * credits_per_million // 1_000_000)


async def account(db: AsyncSession, project_id: UUID, *, lock: bool = False) -> BudgetAccount:
    query = select(BudgetAccount).where(BudgetAccount.project_id == project_id)
    if lock:
        query = query.with_for_update()
    row = await db.scalar(query)
    if row is None:
        row = BudgetAccount(project_id=project_id, state="open")
        db.add(row)
        await db.flush()
    return row


async def cap(db: AsyncSession, project_id: UUID) -> int | None:
    """The approved allocations' sum; None while the project has no allocation (no cap)."""
    rows = list(
        await db.scalars(select(BudgetAllocation).where(BudgetAllocation.project_id == project_id))
    )
    total, any_in_force = 0, False
    for row in rows:
        if row.approval_request_id is not None:
            request = await db.get(ApprovalRequest, row.approval_request_id)
            if request is None or request.state != "approved":
                continue
        total, any_in_force = total + row.amount, True
    return total if any_in_force else None


async def charged(db: AsyncSession, project_id: UUID) -> int:
    query = select(func.coalesce(func.sum(CostEntry.credits), 0)).where(
        CostEntry.project_id == project_id
    )
    return int(await db.scalar(query) or 0)


async def freeze_if_over(db: AsyncSession, project_id: UUID) -> None:
    """Late usage past the cap freezes the account in the same transaction (never drops it)."""
    limit = await cap(db, project_id)
    if limit is None:
        return
    row = await account(db, project_id, lock=True)
    if row.state == "open" and await charged(db, project_id) > limit:
        row.state, row.frozen_at = "frozen", datetime.now(UTC)
        emit(db, "BudgetAccountFrozen", "budget_account", project_id, project_id=project_id)


async def frozen(db: AsyncSession, project_id: UUID) -> bool:
    row = await db.scalar(select(BudgetAccount).where(BudgetAccount.project_id == project_id))
    return row is not None and row.state == "frozen"


def frozen_error() -> APIError:
    return APIError(
        409,
        "ACCOUNT_FROZEN",
        "This project's budget account is frozen: its spend passed the cap. A Project Manager "
        "can raise the cap and reopen the account.",
    )


def exhausted_error() -> APIError:
    return APIError(
        409,
        "BUDGET_EXCEEDED",
        "This project has no credits left under its cap. A Project Manager can ask to raise it.",
    )
