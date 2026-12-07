"""The project's monthly model budget at run time: who may start work, holds, and alerts.

Before a stage run reaches its engine it holds the tokens it may use (`BudgetHold`), never more
than the project's enforced monthly limit and the Platform's monthly limit leave free once the
ledger and the other open holds are counted. The engine is given only what was held, so work
already sent cannot spend past either limit.
"""

from datetime import UTC, datetime
from uuid import UUID, uuid4
from zoneinfo import ZoneInfo

from sqlalchemy import String, and_, case, cast, func, or_, select, text
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.ext.asyncio import AsyncSession

from management.core.errors import APIError
from management.core.roles import ProjectRole
from management.notifications.service import notify_project_members
from management.projects.models import SpendingAlert
from management.projects.settings_service import get_snapshot
from management.projects.spending_service import SpendingUsage, month_bounds, read_usage
from management.research import credits
from management.research.models import (
    BudgetHold,
    CostEntry,
    ResearchRun,
    StageRun,
    active_run_filter,
)
from management.research.platform_settings import load_platform_settings
from management.workspace.models import StudyRecord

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
    """Tokens (input + output) the ledger holds this calendar month (UTC), for one user (their
    runs and the Workspace agent turns they sent) or for the whole Platform. Like the project
    budget, it counts what was already reported."""
    _, start, end = month_bounds(None, ZoneInfo("UTC"), datetime.now(UTC))
    query = select(
        func.coalesce(func.sum(CostEntry.input_tokens + CostEntry.output_tokens), 0)
    ).where(CostEntry.occurred_at >= start, CostEntry.occurred_at < end)
    if user_id is not None:
        runs = select(ResearchRun.id).where(ResearchRun.created_by_user_id == user_id)
        # A turn's sender is the actor of its `turn.started` record. The dashes are dropped
        # because the databases differ in how they write a UUID as text.
        turns = select(func.replace(StudyRecord.payload["turn_id"].as_string(), "-", "")).where(
            StudyRecord.kind == "turn.started", StudyRecord.actor_user_id == user_id
        )
        turn = func.replace(cast(CostEntry.source_id, String), "-", "")
        query = query.where(
            or_(
                CostEntry.run_id.in_(runs),
                and_(CostEntry.source == "workspace", turn.in_(turns)),
            )
        )
    return int(await db.scalar(query) or 0)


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


async def _held(db: AsyncSession, project_id: UUID | None, exclude: UUID) -> int:
    """Tokens open holds set aside and their stages have not used yet."""
    left = BudgetHold.amount - StageRun.tokens_used
    query = (
        select(func.coalesce(func.sum(case((left > 0, left), else_=0)), 0))
        .join(StageRun, StageRun.id == BudgetHold.stage_run_id)
        .where(StageRun.status.in_(("PENDING", "RUNNING")), BudgetHold.stage_run_id != exclude)
    )
    if project_id is not None:
        query = query.where(BudgetHold.project_id == project_id)
    return int(await db.scalar(query) or 0)


async def open_hold_tokens(db: AsyncSession, project_id: UUID) -> int:
    """Tokens the project's open holds set aside and have not used yet."""
    return await _held(db, project_id, None)


async def hold_tokens(db: AsyncSession, stage: StageRun, project_id: UUID, wanted: int):
    """Hold up to `wanted` more tokens for a stage run, on top of what it already used.

    Returns `(granted, reason)`: `granted` is the new tokens the engine may spend; when nothing
    is free, `granted` is 0 and `reason` names the limit (`project_budget_exceeded` or
    `platform_token_limit`) and no hold is changed. Holds are placed one at a time (a lock to
    the end of the transaction), so two stages never both take the same free tokens.
    """
    if db.bind.dialect.name == "postgresql":
        await db.execute(text("SELECT pg_advisory_xact_lock(1807, 1)"))
    free = []
    usage = await _usage(db, project_id)
    if usage is not None and usage.budget.enforced and usage.budget.token_limit is not None:
        spent = usage.totals.tokens or 0
        held = await _held(db, project_id, stage.id)
        free.append((usage.budget.token_limit - spent - held, "project_budget_exceeded"))
    platform = await load_platform_settings(db)
    limit = platform.platform_monthly_token_limit
    free.append(
        (limit - await _month_tokens(db, None) - await _held(db, None, stage.id), "platform")
    )
    # The project's budget account, in credits: frozen holds nothing, and a cap leaves room
    # for what the rate card turns the remaining credits into.
    if await credits.frozen(db, project_id):
        return 0, "account_frozen"
    credit_cap = await credits.cap(db, project_id)
    rate = platform.credits_per_million_tokens
    if credit_cap is not None and rate > 0:
        held = credits.credits_for(await _held(db, project_id, stage.id), rate)
        left = credit_cap - await credits.charged(db, project_id) - held
        free.append((left * 1_000_000 // rate, "project_credits_exhausted"))
    room, reason = min(free)
    if room <= 0:
        return 0, "platform_token_limit" if reason == "platform" else reason
    granted = min(wanted, room)
    hold = await db.get(BudgetHold, stage.id)
    total = (stage.tokens_used or 0) + granted
    if hold is None:
        db.add(BudgetHold(stage_run_id=stage.id, project_id=project_id, amount=total))
    else:
        hold.amount, hold.updated_at = total, datetime.now(UTC)
    return granted, None
