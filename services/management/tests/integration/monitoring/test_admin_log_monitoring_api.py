from datetime import UTC, datetime, timedelta

import pytest

from tests.helpers.harness import Harness
from tests.helpers.identity import login
from tests.helpers.monitoring import login_admin, request_event

BASE = "/api/v1/admin/log-monitoring"


@pytest.mark.asyncio
async def test_monitoring_services_are_admin_only_and_unknown_without_measured_rule(
    harness: Harness,
) -> None:
    async with harness.client() as admin_client, harness.client() as member_client:
        await login_admin(harness, admin_client)
        await login(harness, member_client, uid="member", email="monitoring-member@example.com")

        denied = await member_client.get(f"{BASE}/services")
        assert denied.status_code == 403

        response = await admin_client.get(f"{BASE}/services")
        assert response.status_code == 200, response.text
        assert response.json()["data"][0]["id"] == "platform-api:test"
        assert response.json()["data"][0]["status"] == "unknown"
        assert response.json()["data"][0]["metrics"]["available"] is False


@pytest.mark.asyncio
async def test_events_filter_and_detail_does_not_return_raw_attributes(
    harness: Harness,
) -> None:
    async with harness.client() as client:
        await login_admin(harness, client)
        now = datetime.now(UTC)
        events = [
            request_event(created_at=now - timedelta(seconds=20), status_code=200, duration_ms=12),
            request_event(created_at=now - timedelta(seconds=10), status_code=500, duration_ms=15),
            request_event(created_at=now - timedelta(seconds=5), status_code=404, duration_ms=18),
        ]
        async with harness.factory() as db:
            db.add_all(events)
            await db.commit()

        response = await client.get(
            f"{BASE}/events",
            params={"service_id": "platform-api:test", "level": "ERROR", "limit": 1},
        )
        assert response.status_code == 200, response.text
        body = response.json()
        assert body["meta"]["pagination"]["total"] == 1
        assert len(body["data"]) == 1
        assert body["data"][0]["id"] == str(events[1].id)
        assert "request_body" not in body["data"][0]

        warning_response = await client.get(
            f"{BASE}/events",
            params={"service_id": "platform-api:test", "level": "WARN"},
        )
        assert warning_response.status_code == 200, warning_response.text
        assert warning_response.json()["data"][0]["id"] == str(events[2].id)
        assert warning_response.json()["data"][0]["level"] == "WARN"

        detail = await client.get(f"{BASE}/events/{events[1].id}")
        assert detail.status_code == 200, detail.text
        assert detail.json()["data"]["payload"] == {}
        assert "secret" not in detail.text
