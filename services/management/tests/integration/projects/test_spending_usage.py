from datetime import UTC, datetime
from uuid import UUID, uuid4

import pytest

from management.core.errors import APIError
from management.identity.bootstrap_admin import bootstrap_admin
from management.projects.settings_service import patch_section
from management.projects.spending_service import read_usage
from management.projects.token_ceiling import DEFAULT_CEILING
from management.research.models import CostEntry, CostLedgerStart
from management.research.project_budget import ensure_within_budget
from tests.helpers.harness import Harness
from tests.helpers.identity import login, mutation_headers
from tests.helpers.monitoring import login_admin
from tests.helpers.projects import PROJECTS, add_member, code, create_project


async def save_spending(db, project_id, owner_id, **values):
    await patch_section(
        db,
        project_id=project_id,
        section="spending",
        version=0,
        values=values,
        actor_user_id=owner_id,
        request_id=None,
    )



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


def entry(project_id, when, tokens, *, model="gpt-x", user_id=None):
    """An entry of `tokens` (input, output)."""
    return CostEntry(
        id=uuid4(),
        project_id=project_id,
        user_id=user_id,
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


async def test_budget_status(spent):
    db, project_id, owner_id = spent
    db.add(CostLedgerStart(id=1, started_at=datetime(2026, 1, 1, tzinfo=UTC)))
    db.add(entry(project_id, datetime(2026, 10, 2, tzinfo=UTC), (800, 50)))
    await db.flush()
    await save_spending(db, project_id, owner_id, token_limit=1000, warn_at="80")

    budget = (await read_usage(db, project_id, None, now=NOW)).budget
    assert (budget.status, budget.remaining, budget.used_percent) == ("warning", 150, 85.0)
    assert budget.token_limit == 1000
    assert budget.enforced is True and budget.reason_code is None

    db.add(entry(project_id, datetime(2026, 10, 3, tzinfo=UTC), (400, 0)))
    await db.flush()
    budget = (await read_usage(db, project_id, None, now=NOW)).budget
    assert (budget.status, budget.remaining, budget.used_percent) == ("exceeded", 0, 125.0)


async def test_usage_is_split_by_member_and_older_usage_is_unknown(spent):
    db, project_id, owner_id = spent
    db.add(CostLedgerStart(id=1, started_at=datetime(2026, 1, 1, tzinfo=UTC)))
    october = datetime(2026, 10, 2, tzinfo=UTC)
    db.add_all(
        [
            entry(project_id, october, (100, 0)),
            entry(project_id, october, (300, 50), user_id=owner_id),
            entry(project_id, october, (400, 0), user_id=owner_id, model="claude-y"),
        ]
    )
    await db.flush()
    members = (await read_usage(db, project_id, None, now=NOW)).by_member
    assert [(m.user_id, m.display_name, m.tokens) for m in members] == [
        (str(owner_id), "Owner", 750),
        (None, "Unknown", 100),
    ]


async def test_an_administrators_ceiling_bounds_the_limit(harness: Harness) -> None:
    async with harness.client() as manager_client, harness.client() as admin_client:
        manager = await login(harness, manager_client, uid="manager", email="manager@example.com")
        admin = await login_admin(harness, admin_client)
        project = await create_project(manager_client, manager)
        async with harness.factory() as db:
            db.add(CostLedgerStart(id=1, started_at=datetime(2026, 1, 1, tzinfo=UTC)))
            await db.commit()
        base = f"{PROJECTS}/{project['id']}"
        ceiling = f"/api/v1/admin/projects/{project['id']}/token-ceiling"
        version = 0

        async def save(**values):
            nonlocal version
            answer = await manager_client.patch(
                f"{base}/settings/spending",
                json={"version": version, "values": values},
                headers=mutation_headers(manager["csrf_token"]),
            )
            version += answer.is_success
            return answer

        async def allow(tokens, client=admin_client, session=admin):
            return await client.put(
                ceiling,
                json={"token_ceiling": tokens},
                headers=mutation_headers(session["csrf_token"]),
            )

        async def budget():
            return (await manager_client.get(f"{base}/spending/usage")).json()["data"]["budget"]

        # the default ceiling, and no way to switch the limit off
        assert (await budget())["token_ceiling"] == DEFAULT_CEILING
        assert code(await save(token_limit=DEFAULT_CEILING + 1)) == (422, "ABOVE_TOKEN_CEILING")
        assert (await save(token_limit=DEFAULT_CEILING)).status_code == 200
        assert (await save(capped=False)).status_code == 422

        # the project's own ceiling cuts the limit at once; other settings still save
        assert (await allow(1000, manager_client, manager)).status_code == 403
        assert (await allow(1000)).json()["data"] == {
            "token_ceiling": 1000,
            "own_token_ceiling": 1000,
        }
        assert ((await budget())["token_limit"], (await budget())["token_ceiling"]) == (1000, 1000)
        assert (await save(warn_at="50")).status_code == 200
        assert (await save(token_limit=600, at_limit="notify")).status_code == 200
        (row,) = (await admin_client.get("/api/v1/admin/usage/projects")).json()["data"]
        assert (row["token_ceiling"], row["own_token_ceiling"]) == (1000, 1000)

        # only a notice at the limit: work goes on up to the ceiling
        project_id = UUID(project["id"])
        async with harness.factory() as db:
            db.add(entry(project_id, datetime.now(UTC), (700, 0)))
            await db.flush()
            await ensure_within_budget(db, project_id)
            db.add(entry(project_id, datetime.now(UTC), (300, 0)))
            await db.flush()
            with pytest.raises(APIError) as refused:
                await ensure_within_budget(db, project_id)
            assert refused.value.code == "PROJECT_BUDGET_EXCEEDED"

        # back to the default
        assert (await allow(None)).json()["data"] == {
            "token_ceiling": DEFAULT_CEILING,
            "own_token_ceiling": None,
        }


async def test_only_managers_and_admins_read_usage(harness: Harness) -> None:
    async with (
        harness.client() as manager_client,
        harness.client() as researcher_client,
        harness.client() as outsider_client,
        harness.client() as admin_client,
    ):
        manager = await login(harness, manager_client, uid="manager", email="manager@example.com")
        await login(harness, researcher_client, uid="researcher", email="researcher@example.com")
        await login(harness, outsider_client, uid="outsider", email="outsider@example.com")
        await login(harness, admin_client, uid="admin", email="admin@example.com")
        await bootstrap_admin(
            "admin@example.com", settings=harness.settings, session_factory=harness.factory
        )
        project = await create_project(manager_client, manager)
        await add_member(
            manager_client, manager, project["id"], "researcher@example.com", "researcher"
        )
        async with harness.factory() as db:
            db.add(CostLedgerStart(id=1, started_at=datetime(2026, 1, 1, tzinfo=UTC)))
            await db.commit()
        url = f"{PROJECTS}/{project['id']}/spending/usage"

        response = await manager_client.get(url)
        assert response.status_code == 200, response.text
        data = response.json()["data"]
        assert data["unit"] == "tokens" and data["coverage"]["status"] == "complete"
        assert "from" in data["coverage"] and "from_" not in data["coverage"]
        assert data["project_id"] == str(UUID(project["id"]))
        assert code(await admin_client.get(url)) == (404, "NOT_FOUND")

        assert code(await researcher_client.get(url)) == (403, "ROLE_REQUIRED")
        assert (await outsider_client.get(url)).status_code == 404

        # What is left is for every member, without the models that used it.
        allowance = f"{PROJECTS}/{project['id']}/spending/allowance"
        left = (await researcher_client.get(allowance)).json()["data"]
        assert (left["status"], left["tokens_used"], left["stops"]) == (
            "within_budget",
            0,
            True,
        )
        assert "by_model" not in left
        assert (await outsider_client.get(allowance)).status_code == 404
        assert (await admin_client.get(allowance)).status_code == 404

        details = f"/api/v1/admin/projects/{project['id']}"
        seen = (await admin_client.get(details)).json()["data"]
        assert seen["owner"]["email"] == "manager@example.com"
        counts = ("managers", "researchers", "invited", "datasets", "runs", "storage_bytes")
        assert [seen[k] for k in counts] == [1, 1, 0, 0, 0, 0]
        assert seen["tokens"] == left
        assert (await manager_client.get(details)).status_code == 403

        assert (await manager_client.get(url, params={"month": "2026-13"})).status_code == 422
        future = await manager_client.get(url, params={"month": "2999-01"})
        assert code(future) == (422, "INVALID_TIME_RANGE")
