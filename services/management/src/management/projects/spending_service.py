"""A project's model token usage for one month, from the ledger, against its budget."""

from datetime import UTC, datetime
from decimal import Decimal
from uuid import UUID
from zoneinfo import ZoneInfo

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from management.core.errors import APIError
from management.projects.schemas.spending import (
    ModelUsage,
    SpendingUsage,
    TokenAllowance,
    UsageBudget,
    UsageCoverage,
    UsageTotals,
)
from management.projects.settings_service import get_snapshot
from management.research.models import CostEntry, CostLedgerStart


def month_bounds(
    month: str | None, zone: ZoneInfo, now: datetime
) -> tuple[str, datetime, datetime]:
    """The month as `YYYY-MM` and its [start, end) in UTC, by the project's timezone."""
    local_now = now.astimezone(zone)
    if month is None:
        year, number = local_now.year, local_now.month
    else:
        year, number = int(month[:4]), int(month[5:])
    if (year, number) > (local_now.year, local_now.month):
        raise APIError(422, "INVALID_TIME_RANGE", "Usage cannot be read for a future month")
    start = datetime(year, number, 1, tzinfo=zone)
    end = datetime(year + number // 12, number % 12 + 1, 1, tzinfo=zone)
    return f"{year:04d}-{number:02d}", start.astimezone(UTC), end.astimezone(UTC)


def budget_status(spending: dict, used: int | None, *, complete: bool) -> UsageBudget:
    """The budget as it stands for this usage.

    When the month is not fully covered the total is a floor: a limit it already passes is
    certainly passed, and anything else is unknown.
    """
    warning = int(spending["warn_at"])
    at_limit = spending["at_limit"]
    common = {
        "capped": spending["capped"],
        "warning_percent": warning,
        "at_limit": at_limit,
        # A stored "pause" predates the rule that only stop and notify can be saved.
        "enforced": spending["capped"] and at_limit in ("stop", "pause"),
        "reason_code": {"pause": "PAUSE_TREATED_AS_STOP", "notify": "NOTIFY_ONLY"}.get(at_limit)
        if spending["capped"]
        else None,
    }
    if not spending["capped"]:
        return UsageBudget(
            token_limit=None, remaining=None, used_percent=None, status="uncapped", **common
        )
    limit = int(spending["token_limit"])
    if used is None:
        status = "unknown"
    elif used >= limit:
        status = "exceeded"
    elif used * 100 >= limit * warning:
        status = "warning"
    else:
        status = "within_budget"
    if not complete:
        return UsageBudget(
            token_limit=limit,
            remaining=None,
            used_percent=None,
            status=status if status == "exceeded" else "unknown",
            **common,
        )
    return UsageBudget(
        token_limit=limit,
        remaining=max(limit - used, 0),
        used_percent=float((Decimal(used * 100) / limit).quantize(Decimal("0.01"))),
        status=status,
        **common,
    )


async def read_usage(
    db: AsyncSession,
    project_id: UUID,
    month: str | None,
    *,
    now: datetime | None = None,
    by_model: bool = True,
) -> SpendingUsage:
    """The month's usage. ``by_model=False`` skips the per-model rows (budget checks)."""
    now = now or datetime.now(UTC)
    sections = (await get_snapshot(db, project_id)).sections
    timezone = sections["general"]["timezone"]
    label, start, end = month_bounds(month, ZoneInfo(timezone), now)
    as_of = min(now, end)
    current = end > now

    ledger_start = await db.scalar(
        select(CostLedgerStart.started_at).where(CostLedgerStart.id == 1)
    )
    if ledger_start is not None and ledger_start.tzinfo is None:
        ledger_start = ledger_start.replace(tzinfo=UTC)
    in_month = (
        CostEntry.project_id == project_id,
        CostEntry.occurred_at >= start,
        CostEntry.occurred_at < end,
    )

    if ledger_start is None or ledger_start >= as_of:
        coverage = UsageCoverage(
            status="unavailable", from_=None, reason_code="USAGE_NOT_AVAILABLE"
        )
        totals = UsageTotals(
            tokens=None,
            input_tokens=None,
            output_tokens=None,
        )
        return SpendingUsage(
            project_id=str(project_id),
            month=label,
            timezone=timezone,
            start_at=start,
            end_at=end,
            as_of=as_of,
            coverage=coverage,
            totals=totals,
            budget=budget_status(sections["spending"], None, complete=False) if current else None,
            by_model=[],
        )

    input_tokens, output_tokens = (
        await db.execute(
            select(
                func.coalesce(func.sum(CostEntry.input_tokens), 0),
                func.coalesce(func.sum(CostEntry.output_tokens), 0),
            ).where(*in_month)
        )
    ).one()
    used = int(input_tokens) + int(output_tokens)
    complete = ledger_start <= start
    coverage = UsageCoverage(
        status="complete" if complete else "partial",
        from_=max(start, ledger_start),
        reason_code=None if complete else "PARTIAL_USAGE_COVERAGE",
    )
    totals = UsageTotals(
        tokens=used,
        input_tokens=int(input_tokens),
        output_tokens=int(output_tokens),
    )

    rows = (
        []
        if not by_model
        else await db.execute(
            select(
                CostEntry.provider,
                CostEntry.model,
                func.coalesce(func.sum(CostEntry.input_tokens), 0),
                func.coalesce(func.sum(CostEntry.output_tokens), 0),
            )
            .where(*in_month)
            .group_by(CostEntry.provider, CostEntry.model)
        )
    )
    models = sorted(
        (
            ModelUsage(
                provider=provider,
                model_id=model or "unknown",
                display_name=model or "Unknown model",
                input_tokens=int(model_in),
                output_tokens=int(model_out),
                tokens=int(model_in) + int(model_out),
            )
            for provider, model, model_in, model_out in rows
        ),
        key=lambda row: row.tokens,
        reverse=True,
    )
    return SpendingUsage(
        project_id=str(project_id),
        month=label,
        timezone=timezone,
        start_at=start,
        end_at=end,
        as_of=as_of,
        coverage=coverage,
        totals=totals,
        budget=budget_status(sections["spending"], used, complete=complete) if current else None,
        by_model=models,
    )


async def read_allowance(db: AsyncSession, project_id: UUID) -> TokenAllowance:
    """What is left of this month's tokens, without who or what used them."""
    usage = await read_usage(db, project_id, None, by_model=False)
    budget = usage.budget
    return TokenAllowance(
        month=usage.month,
        resets_at=usage.end_at,
        tokens_used=usage.totals.tokens,
        token_limit=budget.token_limit,
        remaining=budget.remaining,
        used_percent=budget.used_percent,
        status=budget.status,
        stops=budget.enforced,
    )
