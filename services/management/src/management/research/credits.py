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

from management.authority.service import approved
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
    """The approved allocations' sum; None while the project has no allocation (no cap).

    A budget exception (an allocation with `expires_at`) counts in full until it ends. Spend
    above the lasting allocations uses the exceptions that end first; once one ended, only the
    part spent under it before its end stays in the cap, and the rest is gone."""
    rows = list(
        await db.scalars(select(BudgetAllocation).where(BudgetAllocation.project_id == project_id))
    )
    now = datetime.now(UTC)
    lasting, running, ended, any_in_force = 0, 0, [], False
    for row in rows:
        if row.approval_request_id is not None:
            if not await approved(db, row.approval_request_id):
                continue
        any_in_force = True
        if row.expires_at is None:
            lasting += row.amount
        elif _aware(row.expires_at) > now:
            running += row.amount
        else:
            ended.append(row)
    kept = 0
    for row in sorted(ended, key=lambda r: _aware(r.expires_at)):
        spent = await charged(db, project_id, before=row.expires_at)
        kept += min(max(spent - lasting - kept, 0), row.amount)
    return lasting + running + kept if any_in_force else None


def _aware(moment: datetime) -> datetime:
    return moment if moment.tzinfo else moment.replace(tzinfo=UTC)


async def charged(db: AsyncSession, project_id: UUID, *, before: datetime | None = None) -> int:
    query = select(func.coalesce(func.sum(CostEntry.credits), 0)).where(
        CostEntry.project_id == project_id
    )
    if before is not None:
        query = query.where(CostEntry.occurred_at < before)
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
