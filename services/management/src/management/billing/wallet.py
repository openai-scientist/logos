"""A project's credits: given by a plan, a top-up or the Free start, spent by its
studies."""

import asyncio
import logging
from calendar import monthrange
from collections.abc import Collection
from datetime import UTC, datetime, timedelta
from uuid import UUID, uuid4

from sqlalchemy import case, or_, select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.ext.asyncio import AsyncSession

from management.audit.service import record_audit
from management.billing.models import CreditGrant, StudyCredit
from management.billing.settings import PLANS, Product, load_billing
from management.core.clock import as_utc
from management.core.errors import APIError
from management.core.roles import ProjectRole
from management.notifications.service import notify_project_members, tell_project_changed
from management.projects.models import Project

logger = logging.getLogger(__name__)
#: How long before its end a plan with studies left is told of.
REMIND_DAYS = 3
#: Plan credits end first, so they go first; bought ones last.
ORDER = case({"pro": 0, "plus": 0, "free": 1, "topup": 2}, value=CreditGrant.kind)


def after_months(start: datetime, months: int) -> datetime:
    """The same day ``months`` later, or the last day of a shorter month."""
    year, month = divmod(start.year * 12 + start.month - 1 + months, 12)
    return start.replace(
        year=year, month=month + 1, day=min(start.day, monthrange(year, month + 1)[1])
    )


async def active_of(
    db: AsyncSession, project_ids: Collection[UUID], *, lock: bool = False
) -> dict[UUID, list[CreditGrant]]:
    """The grants of each project that can be spent now, in the order they are spent, empty ones
    too."""
    query = (
        select(CreditGrant)
        .where(
            CreditGrant.project_id.in_(project_ids),
            or_(CreditGrant.expires_at.is_(None), CreditGrant.expires_at > datetime.now(UTC)),
        )
        .order_by(ORDER, CreditGrant.expires_at, CreditGrant.created_at, CreditGrant.id)
    )
    if lock:
        query = query.with_for_update().execution_options(populate_existing=True)
    found: dict[UUID, list[CreditGrant]] = {}
    for grant in await db.scalars(query):
        found.setdefault(grant.project_id, []).append(grant)
    return found


async def active(db: AsyncSession, project_id: UUID, *, lock: bool = False) -> list[CreditGrant]:
    return (await active_of(db, [project_id], lock=lock)).get(project_id, [])


def left(grants: list[CreditGrant]) -> int:
    return sum(g.amount - g.used for g in grants)


def _spent() -> APIError:
    return APIError(
        409,
        "PROJECT_CREDITS_SPENT",
        "This project has no studies left. What is under way goes on to its end; a Project Manager "
        "can add studies in Plan & usage.",
    )


async def ensure_credit(db: AsyncSession, project_id: UUID) -> None:
    if left(await active(db, project_id)) <= 0:
        raise _spent()


async def take(
    db: AsyncSession, project_id: UUID, run_id: str, user_id: UUID | None, *, name: str
) -> None:
    """One credit, for the study that this Question Run, called ``name``, starts."""
    grants = await active(db, project_id, lock=True)
    grant = next((g for g in grants if g.used < g.amount), None)
    if grant is None:
        raise _spent()
    grant.used += 1
    db.add(StudyCredit(project_id=project_id, grant_id=grant.id, run_id=run_id, user_id=user_id))
    await db.flush()
    remaining = left(grants)
    record_audit(
        db, actor_user_id=user_id, action="billing.study_used", resource_type="workspace_run",
        resource_id=run_id, project_id=project_id, details={"study": name, "left": remaining},
    )  # fmt: skip
    if remaining <= 1:
        await _tell_managers(db, project_id, "studies_low", str(remaining), actor=user_id)
    await tell_project_changed(db, project_id)


async def _tell_managers(
    db: AsyncSession, project_id: UUID, kind: str, note: str, *, actor: UUID | None = None
) -> None:
    await notify_project_members(
        db, project_id, kind, roles=(ProjectRole.MANAGER,), note=note, actor_user_id=actor
    )


async def remind_of_ending(db: AsyncSession) -> int:
    """Tell the managers of each project whose plan ends within ``REMIND_DAYS`` while studies of
    it are left, once for each end; returns how many projects."""
    now = datetime.now(UTC)
    ending = await db.scalars(
        select(CreditGrant)
        .join(Project, Project.id == CreditGrant.project_id)
        .where(
            CreditGrant.kind.in_(PLANS),
            CreditGrant.used < CreditGrant.amount,
            CreditGrant.reminded_at.is_(None),
            CreditGrant.expires_at > now,
            CreditGrant.expires_at <= now + timedelta(days=REMIND_DAYS),
            Project.archived_at.is_(None),
        )
        .with_for_update(of=CreditGrant, skip_locked=True)
    )
    by_project: dict[UUID, list[CreditGrant]] = {}
    for grant in ending:
        grant.reminded_at = now
        by_project.setdefault(grant.project_id, []).append(grant)
    for project_id, grants in by_project.items():
        ends = as_utc(grants[0].expires_at).isoformat()
        await _tell_managers(db, project_id, "plan_ending", f"{left(grants)}: {ends}")
    return len(by_project)


async def remind_forever(app_state, interval: float = 600.0) -> None:
    while True:
        await asyncio.sleep(interval)
        try:
            async with app_state.session_factory() as db:
                await remind_of_ending(db)
                await db.commit()
        except Exception:  # noqa: BLE001 - a failed pass must not stop the next one
            logger.exception("Reminding of plans that end failed")


async def give_free(db: AsyncSession, project_id: UUID, user_id: UUID) -> None:
    """The Free credits, for the first project this person makes; nothing for the later ones."""
    amount = (await load_billing(db)).free_credits
    now = datetime.now(UTC)
    insert = pg_insert if db.bind.dialect.name == "postgresql" else sqlite_insert
    await db.execute(
        insert(CreditGrant)
        .values(id=uuid4(), project_id=project_id, kind="free", amount=amount, used=0,
                user_id=user_id, created_at=now)
        .on_conflict_do_nothing()
    )  # fmt: skip


def plan_of(grants: list[CreditGrant]) -> tuple[str, datetime | None]:
    """The plan of a project by its active grants, and when it ends; ``free`` without one. It is
    the largest with credits left, or the largest when all are spent."""
    plans = [g for g in grants if g.kind in PLANS]
    if not plans:
        return "free", None
    kinds = {g.kind for g in plans if g.used < g.amount} or {g.kind for g in plans}
    return min(kinds, key=PLANS.index), max(as_utc(g.expires_at) for g in plans)


async def give(
    db: AsyncSession,
    project_id: UUID,
    product: Product,
    credits: int,
    *,
    user_id: UUID | None,
    order_id: UUID | None = None,
    reason: str | None = None,
) -> CreditGrant:
    """A month of a plan, or a top-up, to spend at once. A project has one plan period: another
    month of its plan makes it a month longer, and another plan gives it at least a month from
    today. What is left of the earlier plan credits lasts as long. The caller holds the project
    lock, so that two months bought at once add up."""
    now = datetime.now(UTC)
    if product in PLANS:
        in_force = await active(db, project_id, lock=True)
        plan, ends = plan_of(in_force)
        expires_at = after_months(now, 1)
        if ends is not None:
            expires_at = after_months(ends, 1) if plan == product else max(ends, expires_at)
        for earlier in in_force:
            if earlier.kind in PLANS:
                earlier.expires_at, earlier.reminded_at = expires_at, None
    else:
        expires_at = after_months(now, (await load_billing(db)).topup_months)
    grant = CreditGrant(
        project_id=project_id, kind=product, amount=credits, used=0,
        expires_at=expires_at, user_id=user_id, order_id=order_id, reason=reason,
    )  # fmt: skip
    db.add(grant)
    await db.flush()
    how = "bought" if order_id else "given"
    why = f": {reason}" if reason and not order_id else ""
    await _tell_managers(
        db, project_id, "studies_added", f"{how}: {product}: {credits}{why}", actor=user_id
    )
    await tell_project_changed(db, project_id)
    return grant
