from datetime import UTC, datetime
from uuid import UUID, uuid4

import pytest
from sqlalchemy import func, select

from management.core.errors import APIError
from management.projects.models import Notification
from management.projects.settings_service import patch_section
from management.projects.spending_service import read_usage
from management.research.cost_ledger import record_workspace_usage
from management.research.models import CostEntry, CostLedgerStart
from management.research.project_budget import ensure_within_budget
from tests.helpers.identity import login
from tests.helpers.projects import create_project


@pytest.fixture
async def ledger(harness):
    """An open session, one project and a function that reports a turn's running total."""
    async with harness.client() as client:
        owner = await login(harness, client, uid="owner", email="owner@example.com")
        project_id = UUID((await create_project(client, owner))["id"])
    turn_id = uuid4()
    async with harness.factory() as db:

        async def report(number: int, total_in: int, total_out: int) -> None:
            await record_workspace_usage(
                db, project_id, turn_id, report=number, role="assistant", model="m",
                input_tokens=total_in, output_tokens=total_out,
            )  # fmt: skip
            await db.flush()

        yield db, project_id, UUID(owner["user"]["id"]), report


async def test_running_totals_become_increases_and_a_lower_total_records_nothing(ledger):
    db, project_id, _, report = ledger
    await report(1, 1000, 500)
    await report(2, 3000, 900)
    await report(1, 1000, 500)  # sent again after a retry
    rows = await db.execute(
        select(CostEntry.input_tokens, CostEntry.output_tokens)
        .where(CostEntry.project_id == project_id)
        .order_by(CostEntry.occurred_at)
    )
    assert [tuple(row) for row in rows] == [(1000, 500), (2000, 400)]


async def test_a_spent_budget_stops_new_work_and_alerts_managers_once_a_month(ledger):
    db, project_id, owner_id, report = ledger
    db.add(CostLedgerStart(id=1, started_at=datetime(2026, 1, 1, tzinfo=UTC)))
    await db.flush()
    await patch_section(
        db, project_id=project_id, section="spending", version=0, actor_user_id=owner_id,
        values={"capped": True, "token_limit": 1000, "warn_at": "80", "at_limit": "stop"},
        request_id=None,
    )  # fmt: skip
    await ensure_within_budget(db, project_id)

    async def alerts(kind):
        return await db.scalar(select(func.count(Notification.id)).where(Notification.kind == kind))

    await report(1, 900, 0)
    assert await alerts("budget_warning") == 1
    await report(2, 1200, 0)
    await report(3, 1400, 0)
    assert (await alerts("budget_exceeded"), await alerts("budget_warning")) == (1, 1)

    with pytest.raises(APIError) as info:
        await ensure_within_budget(db, project_id)
    assert (info.value.status_code, info.value.code) == (409, "PROJECT_BUDGET_EXCEEDED")
    budget = (await read_usage(db, project_id, None)).budget
    assert budget.enforced is True and budget.status == "exceeded"
