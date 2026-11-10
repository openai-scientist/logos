"""The project's monthly model budget at run time: who may start work, and alerts.

A soft cap. Admission reads what the ledger holds now and reserves nothing, so work that
was already sent to an engine can still spend past the limit.
"""

from datetime import UTC, datetime
from uuid import UUID, uuid4
from zoneinfo import ZoneInfo

from sqlalchemy import func, select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.ext.asyncio import AsyncSession

from management.core.errors import APIError
from management.core.roles import ProjectRole
from management.notifications.service import notify_project_members
from management.projects.models import SpendingAlert
from management.projects.settings_service import get_snapshot
from management.projects.spending_service import SpendingUsage, month_bounds, read_usage
from management.research.models import CostEntry, ResearchRun, active_run_filter
from management.research.platform_settings import load_platform_settings

ALERT_KINDS = {"warning": "budget_warning", "exceeded": "budget_exceeded"}


async def _usage(db: AsyncSession, project_id: UUID) -> SpendingUsage | None:
    """This month's usage, or None when the project has no limit to check against."""
    if not (await get_snapshot(db, project_id)).sections["spending"]["capped"]:
        return None
    return await read_usage(db, project_id, None, by_model=False)


async def over_budget(db: AsyncSession, project_id: UUID) -> bool:
    """The project spent its limit this month and its settings say to stop then."""
    usage = await _usage(db, project_id)
    return usage is not None and usage.budget.enforced and usage.budget.status == "exceeded"


async def ensure_within_budget(db: AsyncSession, project_id: UUID) -> None:
    if await over_budget(db, project_id):
        raise APIError(
            409,
            "PROJECT_BUDGET_EXCEEDED",
            "This project has used its model budget for the month. A Project Manager can "
            "raise the limit in Settings → Spending.",
        )


async def send_budget_alerts(db: AsyncSession, project_id: UUID) -> None:
    """Tell the Project Managers once a month when spend reaches the warning share or limit."""
    usage = await _usage(db, project_id)
    kind = usage and ALERT_KINDS.get(usage.budget.status)
    if not kind:
        return
    insert = pg_insert if db.bind.dialect.name == "postgresql" else sqlite_insert
    sent = await db.scalar(
        insert(SpendingAlert)
        .values(id=uuid4(), project_id=project_id, period=usage.month, kind=kind)
        .on_conflict_do_nothing(index_elements=["project_id", "period", "kind"])
        .returning(SpendingAlert.id)
    )
    if sent is not None:
        await notify_project_members(db, project_id, kind, roles=(ProjectRole.MANAGER,))


async def _active_runs(db: AsyncSession, user_id: UUID | None) -> int:
    """Runs that count toward the run limits. A run waiting for its researcher's review uses no
    engine and no tokens, so a student who leaves runs unfinished is not locked out."""
    query = select(func.count(ResearchRun.id)).where(
        active_run_filter(), ResearchRun.status != "awaiting_review"
    )
    if user_id is not None:
        query = query.where(ResearchRun.created_by_user_id == user_id)
    return int(await db.scalar(query) or 0)


async def _month_tokens(db: AsyncSession, user_id: UUID | None) -> int:
    """Tokens (input + output) the ledger holds this calendar month (UTC), for one user's runs
    or for the whole Platform. Like the project budget, it counts what was already reported."""
    _, start, end = month_bounds(None, ZoneInfo("UTC"), datetime.now(UTC))
    query = select(
        func.coalesce(func.sum(CostEntry.input_tokens + CostEntry.output_tokens), 0)
    ).where(CostEntry.occurred_at >= start, CostEntry.occurred_at < end)
    if user_id is not None:
        query = query.join(ResearchRun, ResearchRun.id == CostEntry.run_id).where(
            ResearchRun.created_by_user_id == user_id
        )
    return int(await db.scalar(query) or 0)


async def platform_over_token_limit(db: AsyncSession) -> bool:
    """The Platform spent its monthly token limit: a running run ends on its best output."""
    limit = (await load_platform_settings(db)).platform_monthly_token_limit
    return await _month_tokens(db, None) >= limit


async def ensure_token_limits(db: AsyncSession, user_id: UUID) -> None:
    """Refuse work for a user or a Platform that spent its monthly token limit."""
    platform = await load_platform_settings(db)
    if await _month_tokens(db, None) >= platform.platform_monthly_token_limit:
        raise APIError(
            409,
            "PLATFORM_TOKEN_LIMIT",
            "The Platform has used its model tokens for the month. Try again next month, or ask "
            "an administrator to raise the limit.",
        )
    if await _month_tokens(db, user_id) >= platform.user_monthly_token_limit:
        raise APIError(
            409,
            "USER_TOKEN_LIMIT",
            "You have used your model tokens for the month. Try again next month, or ask an "
            "administrator to raise the limit.",
        )


async def ensure_can_start_run(db: AsyncSession, user_id: UUID) -> None:
    """Refuse a new run when the user or the Platform has as many active runs as allowed, or
    has spent its monthly tokens. Runs before any spending."""
    platform = await load_platform_settings(db)
    if await _active_runs(db, None) >= platform.max_active_runs_total:
        raise APIError(
            409,
            "PLATFORM_RUN_LIMIT",
            "The Platform is running as many runs as it allows. Try again when one finishes.",
        )
    if await _active_runs(db, user_id) >= platform.max_active_runs_per_user:
        raise APIError(
            409,
            "USER_RUN_LIMIT",
            "You have as many runs in progress as you may have. Wait for one to finish, or stop "
            "one, then start this run.",
        )
    await ensure_token_limits(db, user_id)
