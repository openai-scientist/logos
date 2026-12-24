import pytest

from management.identity.bootstrap_admin import bootstrap_admin
from tests.helpers.harness import Harness
from tests.helpers.identity import login, mutation_headers
from tests.helpers.projects import PROJECTS, add_member, code, create_project


@pytest.mark.asyncio
async def test_manager_researcher_and_admin_read_a_safe_feed_and_others_cannot(
    harness: Harness,
) -> None:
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
        headers = mutation_headers(manager["csrf_token"])
        saved = await manager_client.patch(
            f"{PROJECTS}/{project['id']}/settings/access",
            json={
                "version": 0,
                "values": {"expiry_days": "14", "domains": ["partner.example.com"]},
            },
            headers=headers,
        )
        assert saved.status_code == 200, saved.text
        url = f"{PROJECTS}/{project['id']}/activity"

        response = await manager_client.get(url)
        assert response.status_code == 200, response.text
        body = response.json()
        items = body["data"]
        assert body["meta"]["pagination"] == {"total": len(items), "limit": 50, "offset": 0}
        assert [item["action"] for item in items] == [
            "settings.updated",
            "member.joined",
            "member.invited",
            # The creator joins with the project.
            "member.joined",
        ]
        settings_item = items[0]
        assert settings_item["category"] == "settings"
        assert settings_item["actor"]["display_name"] == "Manager"
        assert settings_item["resource"] == {
            "type": "project",
            "id": project["id"],
            "stage": None,
            "workspace_id": None,
            "run_id": None,
            "display_name": project["name"],
            "available": True,
        }
        # The private list is named as changed; its value never leaves the audit log.
        assert sorted(settings_item["changes"], key=lambda c: c["field"]) == [
            {"field": "access.domains", "before": None, "after": None},
            {"field": "access.expiry_days", "before": "7", "after": "14"},
        ]
        assert "partner.example.com" not in response.text
        assert "details" not in settings_item and "request_id" not in settings_item
        joined = items[1]
        assert joined["category"] == "members"
        assert joined["resource"]["type"] == "user"
        assert joined["resource"]["display_name"] == "Researcher"

        members = (await manager_client.get(url, params={"category": "members"})).json()
        assert members["meta"]["pagination"]["total"] == 3
        page = (await manager_client.get(url, params={"limit": 1, "offset": 1})).json()
        assert [item["id"] for item in page["data"]] == [items[1]["id"]]
        assert page["meta"]["pagination"]["total"] == 4

        assert code(await admin_client.get(url)) == (404, "NOT_FOUND")
        assert (await researcher_client.get(url)).status_code == 200
        assert code(await outsider_client.get(url)) == (404, "NOT_FOUND")

        archived = await manager_client.post(f"{PROJECTS}/{project['id']}/archive", headers=headers)
        assert archived.status_code == 200, archived.text
        after = (await manager_client.get(url)).json()["data"]
        assert after[0]["action"] == "project.archived"


@pytest.mark.asyncio
async def test_reviewer_cannot_read_the_feed(harness: Harness) -> None:
    async with harness.client() as manager_client, harness.client() as reviewer_client:
        manager = await login(harness, manager_client, uid="manager", email="manager@example.com")
        await login(harness, reviewer_client, uid="reviewer", email="reviewer@example.com")
        project = await create_project(manager_client, manager)
        await add_member(manager_client, manager, project["id"], "reviewer@example.com", "reviewer")
        url = f"{PROJECTS}/{project['id']}/activity"
        assert code(await reviewer_client.get(url)) == (403, "ROLE_REQUIRED")
