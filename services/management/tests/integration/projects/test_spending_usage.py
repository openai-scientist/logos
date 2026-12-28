from datetime import UTC, datetime
from uuid import UUID, uuid4

import pytest

from management.projects.spending_service import read_usage
from management.research.models import CostEntry, CostLedgerStart
from tests.helpers.identity import login
from tests.helpers.projects import create_project

# 2026-10-15 12:00 in Ho Chi Minh City (UTC+7).
NOW = datetime(2026, 10, 15, 5, tzinfo=UTC)


@pytest.fixture
async def spent(harness):
    """A session on a project with its owner: (db, project id, owner id)."""
    async with harness.client() as client:
        owner = await login(harness, client, uid="owner", email="owner@example.com")
        project = await create_project(client, owner)
    async with harness.factory() as db:
        yield db, UUID(project["id"]), UUID(owner["user"]["id"])


def entry(project_id, when, tokens, *, model="gpt-x"):
    """An entry of `tokens` (input, output)."""
    return CostEntry(
        id=uuid4(),
        project_id=project_id,
        source="workspace",
        source_id=uuid4(),
        source_key=uuid4().hex,
        role="assistant",
        provider="openai" if model else None,
        model=model,
        input_tokens=tokens[0],
        output_tokens=tokens[1],
        occurred_at=when,
    )


async def test_month_follows_the_project_timezone_and_counts_tokens(spent):
    db, project_id, _ = spent
    db.add(CostLedgerStart(id=1, started_at=datetime(2026, 9, 1, tzinfo=UTC)))
    db.add_all(
        [
            # 30 Sep 18:00 UTC is already 1 Oct in Ho Chi Minh City.
            entry(project_id, datetime(2026, 9, 30, 18, tzinfo=UTC), (1000, 250)),
            entry(project_id, datetime(2026, 10, 10, tzinfo=UTC), (500, 250), model="claude-y"),
            # Still September there.
            entry(project_id, datetime(2026, 9, 30, 16, tzinfo=UTC), (9000, 0)),
        ]
    )
    await db.flush()

    usage = await read_usage(db, project_id, None, now=NOW)
    assert usage.month == "2026-10" and usage.unit == "tokens"
    assert usage.start_at == datetime(2026, 9, 30, 17, tzinfo=UTC)
    assert usage.end_at == datetime(2026, 10, 31, 17, tzinfo=UTC)
    assert usage.as_of == NOW
    assert usage.coverage.status == "complete"
    assert usage.totals.tokens == 2000
    assert (usage.totals.input_tokens, usage.totals.output_tokens) == (1500, 500)
    assert [(m.model_id, m.tokens) for m in usage.by_model] == [
        ("gpt-x", 1250),
        ("claude-y", 750),
    ]
    assert usage.budget.status == "within_budget" and usage.budget.enforced is True

    september = await read_usage(db, project_id, "2026-09", now=NOW)
    assert september.totals.tokens == 9000 and september.budget is None
    # The ledger began on 1 Sep UTC, after the month began in local time.
    assert september.coverage.status == "partial"
    assert september.coverage.reason_code == "PARTIAL_USAGE_COVERAGE"
