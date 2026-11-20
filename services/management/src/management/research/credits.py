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

from sqlalchemy import case, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from management.authority.service import approved_many
from management.core.errors import APIError
from management.core.sessions import as_utc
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
    # Called on every cost written, so a fixed number of queries whatever the history.
    rows = await in_force(db, project_id)
    if not rows:
        return None
    now = datetime.now(UTC)
    lasting = [r for r in rows if r.expires_at is None]
    running = sum(r.amount for r in rows if r.expires_at and as_utc(r.expires_at) > now)
    ended = sorted(
        (r for r in rows if r.expires_at and as_utc(r.expires_at) <= now),
        key=lambda r: as_utc(r.expires_at),
    )
    spent_before = await _charged_before(db, project_id, [r.expires_at for r in ended])
    kept = 0
    for row, spent in zip(ended, spent_before, strict=True):
        # Only what lasted while the exception ran was there to spend before it; a cut below
        # zero leaves nothing lasting, it does not make room under the exception.
        base = max(
            sum(r.amount for r in lasting if as_utc(r.created_at) < as_utc(row.expires_at)), 0
        )
        kept += min(max(spent - base - kept, 0), row.amount)
    return sum(r.amount for r in lasting) + running + kept


async def in_force(db: AsyncSession, project_id: UUID) -> list[BudgetAllocation]:
    """The project's allocations in force: lowerings, and raises a receipt proves approved."""
    rows = list(
        await db.scalars(select(BudgetAllocation).where(BudgetAllocation.project_id == project_id))
    )
    proven = await approved_many(db, (r.approval_request_id for r in rows))
    return [r for r in rows if r.approval_request_id is None or r.approval_request_id in proven]


async def _charged_before(db: AsyncSession, project_id: UUID, moments: list) -> list[int]:
    """The credits charged before each moment, in one query. Purged credits count for a moment
    after the purge's cutoff only: before it, when they were spent is no longer known, so the
    spend is taken low (a smaller cap), never high."""
    if not moments:
        return []
    sums = [
        func.coalesce(func.sum(case((CostEntry.occurred_at < moment, CostEntry.credits))), 0)
        for moment in moments
    ]
    row = (await db.execute(select(*sums).where(CostEntry.project_id == project_id))).one()
    purged, before = await _purged(db, project_id)
    return [
        int(value or 0) + (purged if before and as_utc(moment) >= as_utc(before) else 0)
        for value, moment in zip(row, moments, strict=True)
    ]


async def _purged(db: AsyncSession, project_id: UUID) -> tuple[int, datetime | None]:
    row = (
        await db.execute(
            select(BudgetAccount.purged_credits, BudgetAccount.purged_before).where(
                BudgetAccount.project_id == project_id
            )
        )
    ).one_or_none()
    return (int(row[0] or 0), row[1]) if row else (0, None)


async def charged(db: AsyncSession, project_id: UUID) -> int:
    """Everything the project was charged, the rows a retention purge removed included."""
    query = select(func.coalesce(func.sum(CostEntry.credits), 0)).where(
        CostEntry.project_id == project_id
    )
    return int(await db.scalar(query) or 0) + (await _purged(db, project_id))[0]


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
