from datetime import UTC, datetime, timedelta
from uuid import UUID, uuid4

import pytest

from management.identity.bootstrap_admin import bootstrap_admin
from management.research.cost_ledger import record_workspace_usage
from tests.helpers.harness import Harness
from tests.helpers.identity import login
from tests.helpers.projects import add_member, create_project, invite_member, remove

USAGE = "/api/v1/admin/usage/projects"


@pytest.mark.asyncio
async def test_platform_admin_sees_tokens_per_project(harness: Harness) -> None:
    async with harness.client() as admin_client, harness.client() as manager_client:
        await login(harness, admin_client, uid="admin", email="admin@example.com")
        await bootstrap_admin(
            "admin@example.com", settings=harness.settings, session_factory=harness.factory
        )
        manager = await login(harness, manager_client, uid="manager", email="manager@example.com")
        project = await create_project(manager_client, manager)
        quiet = await create_project(manager_client, manager, name="Quiet study")

        async with harness.factory() as db:
            for tokens in (3_250, 1_500):
                await record_workspace_usage(
                    db, UUID(project["id"]), uuid4(), user_id=None, report=1, role="assistant",
                    model="m", input_tokens=tokens, output_tokens=0,
                )  # fmt: skip
            await db.commit()

        assert (await manager_client.get(USAGE)).status_code == 403

        usage = await admin_client.get(USAGE)
        assert usage.status_code == 200, usage.text
        assert usage.json()["meta"]["pagination"]["total"] == 2
        busy, idle = usage.json()["data"]
        assert busy["project_id"] == project["id"]
        assert busy["tokens_used"] == 4_750
        assert busy["last_used_at"] is not None

        found = (await admin_client.get(USAGE, params={"q": project["name"].upper()})).json()
        assert [item["project_id"] for item in found["data"]] == [project["id"]]
        assert found["meta"]["pagination"]["total"] == 1
        nothing = (await admin_client.get(USAGE, params={"q": "no such project"})).json()
        assert (nothing["data"], nothing["meta"]["pagination"]["total"]) == ([], 0)
        assert idle["project_id"] == quiet["id"]
        assert idle["tokens_used"] == 0
        assert idle["last_used_at"] is None

        tomorrow = (datetime.now(UTC) + timedelta(days=1)).isoformat()
        later = (await admin_client.get(USAGE, params={"from": tomorrow})).json()["data"]
        assert [item["tokens_used"] for item in later] == [0, 0]
        naive = await admin_client.get(USAGE, params={"from": "2026-01-01T00:00:00"})
        assert naive.status_code == 422


@pytest.mark.asyncio
async def test_each_project_lists_its_active_managers_and_nobody_else(harness: Harness) -> None:
    async with (
        harness.client() as admin_client,
        harness.client() as owner_client,
        harness.client() as amy_client,
        harness.client() as bob_client,
        harness.client() as pending_client,
        harness.client() as researcher_client,
        harness.client() as reviewer_client,
    ):
        await login(harness, admin_client, uid="admin", email="admin@example.com")
        await bootstrap_admin(
            "admin@example.com", settings=harness.settings, session_factory=harness.factory
        )
        owner = await login(harness, owner_client, uid="zed", email="zed@example.com")
        await login(harness, amy_client, uid="amy", email="amy@example.com")
        await login(harness, bob_client, uid="bob", email="bob@example.com")
        await login(harness, pending_client, uid="pat", email="pat@example.com")
        await login(harness, researcher_client, uid="rae", email="rae@example.com")
        await login(harness, reviewer_client, uid="rex", email="rex@example.com")
        project = await create_project(owner_client, owner, name="Managed")
        alone = await create_project(owner_client, owner, name="Alone")

        await add_member(owner_client, owner, project["id"], "amy@example.com", "project_manager")
        gone = await add_member(
            owner_client, owner, project["id"], "bob@example.com", "project_manager"
        )
        assert (await remove(owner_client, owner, project["id"], gone["id"])).status_code == 200
        # Invited, not yet accepted: not a manager of anything.
        await invite_member(
            owner_client, owner, project["id"], "pat@example.com", "project_manager"
        )
        await add_member(owner_client, owner, project["id"], "rae@example.com", "researcher")
        await add_member(owner_client, owner, project["id"], "rex@example.com", "reviewer")

        items = {
            item["project_id"]: item for item in (await admin_client.get(USAGE)).json()["data"]
        }
        managers = items[project["id"]]["managers"]
        # The owner first, then by name: amy sorts before zed but the owner leads.
        assert [m["display_name"] for m in managers] == ["Zed", "Amy"]
        assert set(managers[0]) == {"user_id", "display_name", "avatar_url"}
        assert managers[0]["avatar_url"] is None
        assert [m["display_name"] for m in items[alone["id"]]["managers"]] == ["Zed"]
