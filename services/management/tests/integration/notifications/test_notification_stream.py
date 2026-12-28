import pytest

from tests.helpers.harness import ORIGIN, Harness
from tests.helpers.identity import login, mutation_headers
from tests.helpers.notifications import NOTIFICATIONS, STREAM, open_stream
from tests.helpers.projects import PROJECTS, create_project, invite_member


@pytest.mark.asyncio
async def test_stream_delivers_new_notifications_and_read_changes(harness: Harness) -> None:
    async with harness.client() as manager_client, harness.client() as member_client:
        manager = await login(harness, manager_client, uid="manager", email="manager@example.com")
        member = await login(harness, member_client, uid="member", email="member@example.com")
        project = await create_project(manager_client, manager)

        async with open_stream(harness, member_client) as (started, stream):
            assert started["status"] == 200
            headers = dict(started["headers"])
            assert headers[b"content-type"].startswith(b"text/event-stream")
            assert headers[b"cache-control"] == b"no-cache, no-transform"
            assert headers[b"x-accel-buffering"] == b"no"
            assert await stream.snapshot() == {"items": [], "unread_count": 0}

            membership = await invite_member(
                manager_client, manager, project["id"], "member@example.com", "researcher"
            )
            created = await stream.snapshot()
            assert created["unread_count"] == 1
            assert [item["kind"] for item in created["items"]] == ["project_invited"]
            assert created["items"][0]["project_name"] == project["name"]
            notification_id = created["items"][0]["id"]

            read = await member_client.post(
                f"{NOTIFICATIONS}/{notification_id}/read",
                headers=mutation_headers(member["csrf_token"]),
            )
            assert read.status_code == 200
            changed = await stream.snapshot()
            assert changed["unread_count"] == 0
            assert changed["items"][0]["read_at"] is not None

            removed = await manager_client.delete(
                f"{PROJECTS}/{project['id']}/members/{membership['id']}",
                headers=mutation_headers(manager["csrf_token"]),
            )
            assert removed.status_code == 200
            assert await stream.snapshot() == {"items": [], "unread_count": 0}


@pytest.mark.asyncio
async def test_stream_requires_a_session(harness: Harness) -> None:
    async with harness.client() as client:
        response = await client.get(STREAM, headers={"Origin": ORIGIN})
    assert response.status_code == 401
    assert response.json()["error"]["code"] == "UNAUTHENTICATED"


@pytest.mark.asyncio
async def test_an_open_stream_ends_when_its_session_is_revoked(harness: Harness, monkeypatch):
    # The harness has one SQLite connection: a keep-alive that closes its session in the middle
    # of the sign-out would roll the sign-out back, so the stream is quiet until that is done.
    monkeypatch.setattr("management.notifications.router.KEEP_ALIVE_SECONDS", 1)
    async with harness.client() as client:
        member = await login(harness, client, uid="member", email="member@example.com")
        async with open_stream(harness, client) as (_, stream):
            await stream.snapshot()
            out = await client.post(
                "/api/v1/auth/logout", headers=mutation_headers(member["csrf_token"])
            )
            assert out.status_code == 200
            frame = await stream.frame()
            assert frame.startswith("event: session-ended"), frame
