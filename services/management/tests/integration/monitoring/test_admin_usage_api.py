from datetime import UTC, datetime, timedelta

import pytest

from management.identity.bootstrap_admin import bootstrap_admin
from tests.helpers.harness import Harness
from tests.helpers.identity import login
from tests.helpers.projects import create_project
from tests.helpers.research import RUN_BUDGET, ready_project, report, start_run

USAGE = "/api/v1/admin/usage/projects"


@pytest.mark.asyncio
async def test_platform_admin_sees_runs_and_tokens_per_project(harness: Harness) -> None:
    async with harness.client() as admin_client, harness.client() as manager_client:
        await login(harness, admin_client, uid="admin", email="admin@example.com")
        await bootstrap_admin(
            "admin@example.com", settings=harness.settings, session_factory=harness.factory
        )
        manager = await login(harness, manager_client, uid="manager", email="manager@example.com")
        project, version = await ready_project(manager_client, manager)
        quiet = await create_project(manager_client, manager, name="Quiet study")

        first = (
            await start_run(
                manager_client, manager, project["id"], version["id"], token_budget=8_000_000
            )
        ).json()["data"]
        await report(manager_client, first["id"], status="completed", tokens_used=3_250)
        second = (await start_run(manager_client, manager, project["id"], version["id"])).json()[
            "data"
        ]
        await report(manager_client, second["id"], status="failed:write", tokens_used=1_500)
        await start_run(manager_client, manager, project["id"], version["id"])

        assert (await manager_client.get(USAGE)).status_code == 403

        usage = await admin_client.get(USAGE)
        assert usage.status_code == 200, usage.text
        assert usage.json()["meta"]["pagination"]["total"] == 2
        busy, idle = usage.json()["data"]
        assert busy["project_id"] == project["id"]
        assert busy["run_count"] == 3
        assert busy["runs_by_status"] == {"completed": 1, "failed": 1, "running": 1}
        assert busy["tokens_used"] == 4_750
        assert busy["token_budget"] == 8_000_000 + 2 * RUN_BUDGET
        assert busy["last_run_at"] is not None

        found = (await admin_client.get(USAGE, params={"q": project["name"].upper()})).json()
        assert [item["project_id"] for item in found["data"]] == [project["id"]]
        assert found["meta"]["pagination"]["total"] == 1
        nothing = (await admin_client.get(USAGE, params={"q": "no such project"})).json()
        assert (nothing["data"], nothing["meta"]["pagination"]["total"]) == ([], 0)
        assert idle["project_id"] == quiet["id"]
        assert idle["run_count"] == 0
        assert idle["runs_by_status"] == {}
        assert idle["tokens_used"] == 0
        assert idle["last_run_at"] is None

        tomorrow = (datetime.now(UTC) + timedelta(days=1)).isoformat()
        later = (await admin_client.get(USAGE, params={"from": tomorrow})).json()["data"]
        assert [item["run_count"] for item in later] == [0, 0]
        naive = await admin_client.get(USAGE, params={"from": "2026-01-01T00:00:00"})
        assert naive.status_code == 422
