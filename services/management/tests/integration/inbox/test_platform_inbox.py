from datetime import UTC, datetime

import pytest

from management.inbox.service import _PROVIDERS, InboxItem, register_inbox_provider
from tests.helpers.harness import Harness
from tests.helpers.identity import login, mutation_headers
from tests.helpers.projects import PROJECTS, add_member, create_project

INBOX = "/api/v1/inbox/platform"


@pytest.mark.asyncio
async def test_the_inbox_lists_invitations_and_requests_waiting_for_me(harness: Harness) -> None:
    async with (
        harness.client() as manager_client,
        harness.client() as steward_client,
        harness.client() as asker_client,
        harness.client() as guest_client,
    ):
        manager = await login(harness, manager_client, uid="manager", email="manager@example.com")
        await login(harness, steward_client, uid="steward", email="steward@example.com")
        await login(harness, asker_client, uid="asker", email="asker@example.com")
        await login(harness, guest_client, uid="guest", email="guest@example.com")
        project = await create_project(manager_client, manager)
        pid = project["id"]
        await add_member(manager_client, manager, pid, "steward@example.com", "researcher")
        await add_member(manager_client, manager, pid, "asker@example.com", "researcher")
        # Someone invited but not yet in the project.
        invite = await manager_client.post(
            f"{PROJECTS}/{pid}/members",
            json={"email": "guest@example.com", "role": "researcher"},
            headers=mutation_headers(manager["csrf_token"]),
        )
        assert invite.status_code == 201, invite.text

        guest_items = (await guest_client.get(INBOX)).json()
        assert guest_items["meta"]["pagination"]["total"] == 1
        item = guest_items["data"][0]
        assert (item["kind"], item["project_id"]) == ("project_invitation", pid)
        assert item["data"]["role"] == "researcher"
        assert item["data"]["expired"] is False

        # Nothing waits for the others.
        assert (await steward_client.get(INBOX)).json()["data"] == []
        assert (await asker_client.get(INBOX)).json()["data"] == []
        assert (await manager_client.get(INBOX)).json()["data"] == []


@pytest.mark.asyncio
async def test_another_service_can_add_a_kind_of_item(harness: Harness) -> None:
    async def gate_items(_db, user_id):
        return [
            InboxItem(
                kind="run_gate",
                id="gate-1",
                created_at=datetime.now(UTC),
                project_id=None,
                project_name=None,
                title="A run needs your answer",
                data={"run_id": "r1"},
            )
        ]

    register_inbox_provider("run_gate", gate_items)
    try:
        async with harness.client() as client:
            await login(harness, client, uid="someone", email="someone@example.com")
            items = (await client.get(INBOX)).json()["data"]
            assert [i["kind"] for i in items] == ["run_gate"]
    finally:
        _PROVIDERS.pop("run_gate", None)
