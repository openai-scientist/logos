"""The project's monthly model budget: who may start work, and alerts."""

from uuid import UUID, uuid4

from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.ext.asyncio import AsyncSession

from management.core.errors import APIError
from management.core.roles import ProjectRole
from management.notifications.service import notify_project_members
from management.projects.models import SpendingAlert
from management.projects.schemas.spending import UsageBudget
from management.projects.spending_service import read_usage

ALERT_KINDS = {"warning": "budget_warning", "exceeded": "budget_exceeded"}


async def _budget(db: AsyncSession, project_id: UUID) -> tuple[str, UsageBudget]:
    """This month and the budget as it stands in it."""
    usage = await read_usage(db, project_id, None, details=False)
    return usage.month, usage.budget


async def ensure_within_budget(db: AsyncSession, project_id: UUID) -> None:
    """Refuse more work once the limit is spent and work stops at it (``budget_status``)."""
    _, budget = await _budget(db, project_id)
    if not (budget.enforced and budget.status == "exceeded"):
        return
    raise APIError(
        409,
        "PROJECT_BUDGET_EXCEEDED",
        "This project has used its tokens for the month. "
        + (
            "A Project Manager can raise the limit in Settings → Spending."
            if budget.token_limit < budget.token_ceiling
            else "Its limit is the highest an administrator allows: ask them to raise it."
        ),
    )


async def send_budget_alerts(db: AsyncSession, project_id: UUID) -> None:
    """Tell the Project Managers once a month when spend reaches the warning share or limit."""
    month, budget = await _budget(db, project_id)
    kind = ALERT_KINDS.get(budget.status)
    if not kind:
        return
    insert = pg_insert if db.bind.dialect.name == "postgresql" else sqlite_insert
    sent = await db.scalar(
        insert(SpendingAlert)
        .values(id=uuid4(), project_id=project_id, period=month, kind=kind)
        .on_conflict_do_nothing(index_elements=["project_id", "period", "kind"])
        .returning(SpendingAlert.id)
    )
    if sent is not None:
        await notify_project_members(db, project_id, kind, roles=(ProjectRole.MANAGER,))
