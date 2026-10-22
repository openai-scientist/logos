from datetime import UTC, datetime, timedelta
from uuid import uuid4

import pytest

from management.audit import cursor
from management.audit.models import AuditEvent
from tests.helpers.harness import Harness
from tests.helpers.identity import login
from tests.helpers.monitoring import login_admin

BASE = "/api/v1/admin/audit-log"


async def _seed(harness: Harness, *events: AuditEvent) -> None:
    async with harness.factory() as db:
        db.add_all(events)
        await db.commit()


def _event(created_at: datetime, *, action: str = "test.action", **fields) -> AuditEvent:
    return AuditEvent(
        id=fields.pop("id", uuid4()),
        actor_user_id=None,
        action=action,
        resource_type=fields.pop("resource_type", "test"),
        resource_id="1",
        created_at=created_at,
        details=fields.pop("details", {}),
        **fields,
    )


@pytest.mark.asyncio
async def test_history_has_no_default_window_and_pages_without_duplicates(
    harness: Harness,
) -> None:
    now = datetime.now(UTC)
    old = _event(now - timedelta(days=3))
    same_time = now - timedelta(minutes=1)
    tied = sorted((uuid4() for _ in range(3)), reverse=True)
    await _seed(harness, old, *(_event(same_time, id=event_id) for event_id in tied))

    async with harness.client() as client:
        await login_admin(harness, client)
        seen: list[str] = []
        params: dict = {"limit": 2, "action": "test.action"}
        for _ in range(3):
            response = await client.get(f"{BASE}/events", params=params)
            assert response.status_code == 200, response.text
            page = response.json()["data"]
            seen += [item["id"] for item in page["items"]]
            if not page["has_more"]:
                assert page["next_before"] is None
                break
            params["before"] = page["next_before"]

    assert seen == [str(event_id) for event_id in tied] + [str(old.id)]


@pytest.mark.asyncio
async def test_filters_and_time_range_bounds(harness: Harness) -> None:
    base = datetime(2026, 10, 1, tzinfo=UTC)
    project_id = uuid4()
    inside = _event(base, project_id=project_id, request_id="req-1")
    at_end = _event(base + timedelta(hours=1), project_id=project_id, request_id="req-1")
    other = _event(base, resource_type="other", request_id="req-1")
    await _seed(harness, inside, at_end, other)

    async with harness.client() as client:
        await login_admin(harness, client)
        response = await client.get(
            f"{BASE}/events",
            params={
                "project_id": str(project_id),
                "request_id": "req-1",
                "from": base.isoformat(),
                "to": (base + timedelta(hours=1)).isoformat(),
            },
        )
        assert response.status_code == 200, response.text
        assert [item["id"] for item in response.json()["data"]["items"]] == [str(inside.id)]

        response = await client.get(
            f"{BASE}/events", params={"resource_type": "other", "action": "  test.action "}
        )
        assert [item["id"] for item in response.json()["data"]["items"]] == [str(other.id)]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("params", "code"),
    [
        ({"from": "2026-10-01T00:00:00+00:00"}, "INVALID_TIME_RANGE"),
        ({"from": "2026-10-01T00:00:00", "to": "2026-10-02T00:00:00"}, "INVALID_TIME_RANGE"),
        (
            {"from": "2026-10-02T00:00:00+00:00", "to": "2026-10-01T00:00:00+00:00"},
            "INVALID_TIME_RANGE",
        ),
        ({"action": "   "}, "INVALID_AUDIT_ACTION"),
        ({"before": "garbage"}, "INVALID_AUDIT_CURSOR"),
    ],
)
async def test_invalid_queries_are_rejected(harness: Harness, params: dict, code: str) -> None:
    async with harness.client() as client:
        await login_admin(harness, client)
        response = await client.get(f"{BASE}/events", params=params)
    assert response.status_code == 422, response.text
    assert response.json()["error"]["code"] == code


@pytest.mark.asyncio
async def test_cursor_bound_to_filters_and_existing_rows(harness: Harness) -> None:
    now = datetime.now(UTC)
    rows = [_event(now - timedelta(seconds=index)) for index in range(3)]
    await _seed(harness, *rows)

    async with harness.client() as client:
        await login_admin(harness, client)
        first = await client.get(f"{BASE}/events", params={"limit": 1})
        next_before = first.json()["data"]["next_before"]

        mismatch = await client.get(
            f"{BASE}/events", params={"limit": 1, "before": next_before, "action": "x"}
        )
        assert mismatch.json()["error"]["code"] == "INVALID_AUDIT_CURSOR"

        unfiltered = dict.fromkeys(
            ("project_id", "action", "resource_type", "actor_user_id", "request_id", "from", "to")
        )
        forged = cursor.encode(now, uuid4(), unfiltered)
        response = await client.get(f"{BASE}/events", params={"before": forged})
        assert response.status_code == 422
        assert response.json()["error"]["code"] == "INVALID_AUDIT_CURSOR"

        pruned = cursor.encode(now - timedelta(days=400), uuid4(), unfiltered)
        response = await client.get(f"{BASE}/events", params={"before": pruned})
        assert response.status_code == 409
        assert response.json()["error"]["code"] == "AUDIT_CURSOR_EXPIRED"


@pytest.mark.asyncio
async def test_detail_sanitizes_and_404s(harness: Harness) -> None:
    event = _event(
        datetime.now(UTC),
        details={"role": "manager", "api_key": "sk-123", "note": "Bearer abc"},
    )
    await _seed(harness, event)

    async with harness.client() as client:
        await login_admin(harness, client)
        response = await client.get(f"{BASE}/events/{event.id}")
        assert response.status_code == 200, response.text
        item = response.json()["data"]
        assert item["details"] == {"role": "manager", "note": "•••"}
        assert item["cursor"]

        listed = await client.get(f"{BASE}/events", params={"action": "test.action"})
        assert listed.json()["data"]["items"][0]["details"] == item["details"]

        missing = await client.get(f"{BASE}/events/{uuid4()}")
        assert missing.status_code == 404
        assert missing.json()["error"]["code"] == "NOT_FOUND"


@pytest.mark.asyncio
async def test_non_admins_are_rejected(harness: Harness) -> None:
    async with harness.client() as anonymous, harness.client() as member:
        assert (await anonymous.get(f"{BASE}/events")).status_code == 401
        await login(harness, member, uid="member", email="audit-member@example.com")
        response = await member.get(f"{BASE}/events")
        assert response.status_code == 403
        assert response.json()["error"]["code"] == "ROLE_REQUIRED"
        assert (await member.get(f"{BASE}/events/{uuid4()}")).status_code == 403
