"""Purge cost ledger rows past retention; nothing else ever deletes or changes them.

A row is kept while it is younger than `ledger_retention_days`, and while any legal hold on its
project is not released, even after the project itself was deleted.
"""

from datetime import UTC, datetime, timedelta

from fastapi import APIRouter, Depends, Request
from pydantic import BaseModel
from sqlalchemy import delete, func, select, text
from sqlalchemy.ext.asyncio import AsyncSession

from management.access.service import require_platform_admin
from management.audit.service import record_audit
from management.core.clock import as_utc
from management.core.responses import ApiResponse, ok
from management.core.sessions import (
    Principal,
    ensure_recent_auth,
    require_active_csrf,
)
from management.db.session import get_db
from management.projects.legal_holds import held_project_ids, lock_holds
from management.research import credits
from management.research.models import CostEntry


async def purge_expired(db: AsyncSession, retention_days: int) -> int:
    """Delete rows older than retention outside held projects; returns how many. Their credits
    move to the project's budget account first, so the account stays charged with them."""
    cutoff = datetime.now(UTC) - timedelta(days=retention_days)
    scope = [CostEntry.occurred_at < cutoff]
    await lock_holds(db)
    held = await held_project_ids(db)
    if held:
        scope.append(CostEntry.project_id.not_in(held))
    totals = await db.execute(
        select(CostEntry.project_id, func.sum(CostEntry.credits))
        .where(*scope)
        .group_by(CostEntry.project_id)
        .order_by(CostEntry.project_id)
    )
    for project_id, total in totals.all():
        row = await credits.account(db, project_id, lock=True)
        # The exceptions that ended before the cutoff keep what was spent under them; that is
        # worked out now, while the rows that show it still exist.
        allocations = await credits.in_force(db, project_id)
        row.kept_credits = await credits.kept(
            db,
            project_id,
            [r for r in allocations if r.expires_at is None],
            [r for r in allocations if r.expires_at and as_utc(r.expires_at) <= cutoff],
        )
        row.purged_credits = (row.purged_credits or 0) + int(total or 0)
        row.purged_before = cutoff
    query = delete(CostEntry).where(*scope)
    if db.bind.dialect.name == "postgresql":
        await db.execute(text("SET LOCAL logos.ledger_purge = 'on'"))
    result = await db.execute(query.execution_options(synchronize_session=False))
    if db.bind.dialect.name == "postgresql":
        await db.execute(text("SET LOCAL logos.ledger_purge = 'off'"))
    return int(result.rowcount or 0)


router = APIRouter(prefix="/admin/ledger", tags=["monitoring"])


class PurgeOut(BaseModel):
    purged: int
    retention_days: int


@router.post(
    "/purge",
    response_model=ApiResponse[PurgeOut],
    dependencies=[Depends(require_active_csrf)],
    summary="Delete cost ledger rows past retention, except those of held projects",
)
async def purge(
    request: Request,
    principal: Principal = Depends(require_platform_admin),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[PurgeOut]:
    ensure_recent_auth(request, principal)
    days = request.app.state.settings.ledger_retention_days
    purged = await purge_expired(db, days)
    record_audit(
        db,
        actor_user_id=principal.user.id,
        action="ledger.purged",
        resource_type="cost_ledger",
        resource_id="cost_entries",
        request_id=getattr(request.state, "request_id", None),
        details={"purged": purged, "retention_days": days},
    )
    return ok(PurgeOut(purged=purged, retention_days=days))
