from datetime import UTC, datetime, timedelta
from uuid import uuid4

import httpx
import pytest
from sqlalchemy import select

from management.core import telemetry
from management.core.engine_settings import EngineSettings
from management.monitoring.models import MonitoringEvent, MonitoringWorkerState
from management.research.engines.client import EngineClient, EngineUnavailable
from tests.helpers.harness import Harness
from tests.helpers.identity import login, mutation_headers
from tests.helpers.monitoring import login_admin

BASE = "/api/v1/admin/log-monitoring"
ENGINE_KEY_HEADER = {"X-Service-Key": "test-service-key"}


async def stored(harness: Harness, event_type: str) -> list[MonitoringEvent]:
    async with harness.factory() as db:
        return list(
            await db.scalars(
                select(MonitoringEvent).where(MonitoringEvent.event_type == event_type)
            )
        )


def test_attributes_keep_only_allowlisted_primitive_values() -> None:
    cleaned = telemetry.sanitize_attributes(
        "engine.request.failed",
        {
            "operation": "GET /runs/:id",
            "target": "https://engine.internal/secret",
            "error_code": "Bearer abc.def",
            "request_body": "prompt text",
        },
    )
    assert cleaned == {"operation": "GET /runs/:id"}
    assert telemetry.sanitize_attributes("unknown.type", {"operation": "x"}) == {}
    long = telemetry.sanitize_attributes("api.exception", {"error_class": "E" * 500})
    assert len(long["error_class"]) == telemetry.MAX_ATTRIBUTE_TEXT
    assert (
        telemetry.build_event("custom.event", service="s", environment="e", worker_id="w") is None
    )


def test_emit_never_raises_into_the_caller() -> None:
    def broken(*_args, **_kwargs):
        raise RuntimeError("queue gone")

    telemetry.set_sink(broken)
    try:
        telemetry.emit("api.exception")
    finally:
        telemetry.set_sink(None)


@pytest.mark.asyncio
async def test_api_errors_and_auth_rejections_are_recorded_and_listed(harness: Harness) -> None:
    async def explode():
        raise ValueError("database password is hunter2")

    harness.app.add_api_route("/api/v1/explode-for-telemetry", explode)
    writer = harness.app.state.monitoring_telemetry
    # Events queue up and the writer persists them after the requests: the test database is
    # one shared SQLite connection, so a concurrent request rollback could undo a batch.
    telemetry.set_sink(writer.submit_event)  # the app lifespan does this in production
    async with harness.client() as admin, harness.client() as member:
        await login_admin(harness, admin)
        await login(harness, member, uid="member", email="telemetry-member@example.com")
        assert (await admin.get("/api/v1/explode-for-telemetry")).status_code == 500
        assert (await member.get(f"{BASE}/services")).status_code == 403
        async with harness.client() as anonymous:
            assert (await anonymous.get("/api/v1/auth/me")).status_code == 401
        # A mutation with a wrong CSRF token, then one from a foreign origin.
        wrong_token = await member.post(
            "/api/v1/projects", json={"name": "x"}, headers=mutation_headers("wrong")
        )
        assert wrong_token.json()["error"]["code"] == "CSRF_INVALID", wrong_token.text
        no_origin = await member.post("/api/v1/projects", json={"name": "x"})
        assert no_origin.json()["error"]["code"] == "ORIGIN_NOT_ALLOWED", no_origin.text
        assert (await admin.get(f"{BASE}/events", params={"limit": 0})).status_code == 422
        await writer.start()
        await writer.close()

        [crash] = await stored(harness, "api.exception")
        assert crash.level == "error" and crash.status_code == 500
        assert crash.attributes["error_class"] == "ValueError"
        assert len(crash.attributes["fingerprint"]) == 16
        assert "hunter2" not in str(crash.attributes) + crash.message
        assert {
            e.attributes["error_code"] for e in await stored(harness, "auth.access_denied")
        } == {"ROLE_REQUIRED"}
        assert await stored(harness, "auth.session_rejected")
        for response, event_type in (
            (wrong_token, "auth.csrf_rejected"),
            (no_origin, "auth.origin_rejected"),
        ):
            events = await stored(harness, event_type)
            request_id = response.headers["X-Request-ID"]
            assert [e.attributes for e in events if e.request_id == request_id] == [
                {"error_code": response.json()["error"]["code"]}
            ], [(e.request_id, e.attributes) for e in events]
        [invalid] = await stored(harness, "api.validation_failed")
        assert invalid.attributes["error_count"] == 1

        listed = await admin.get(f"{BASE}/events", params={"event_type": "api.exception"})
        assert listed.status_code == 200, listed.text
        [item] = listed.json()["data"]
        assert item["source"] == "api"
        assert item["attributes"]["error_class"] == "ValueError"


@pytest.mark.asyncio
async def test_engine_calls_report_operation_target_and_outcome() -> None:
    events: list[tuple[str, dict]] = []
    telemetry.set_sink(lambda event_type, **fields: events.append((event_type, fields)))
    run_id = str(uuid4())

    def answer(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, json={"code": "DOWN"})

    client = EngineClient(
        "hypothesis",
        EngineSettings(base_url="http://hypothesis.test", service_key="k"),
        transport=httpx.MockTransport(answer),
    )
    try:
        with pytest.raises(EngineUnavailable):
            await client.get_run(run_id)
    finally:
        telemetry.set_sink(None)

    [(event_type, fields)] = events
    assert event_type == "engine.request.failed"
    assert fields["status_code"] == 503 and fields["duration_ms"] >= 0
    assert fields["attributes"]["target"] == "hypothesis"
    assert fields["attributes"]["error_code"] == "UNAVAILABLE"
    assert run_id not in fields["attributes"]["operation"]
    assert fields["attributes"]["operation"].startswith("GET /")


@pytest.mark.asyncio
async def test_engine_ingress_accepts_only_allowlisted_types_with_the_engine_key(
    harness: Harness,
) -> None:
    url = "/api/v1/internal/engines/hypothesis/telemetry"
    writer = harness.app.state.monitoring_telemetry
    async with harness.client() as client:
        denied = await client.post(
            url, json={"events": [{"event_type": "service.ready"}]}, headers={"X-Service-Key": "x"}
        )
        assert denied.status_code == 401
        rejected = await client.post(
            url,
            json={"events": [{"event_type": "http.request.completed"}]},
            headers=ENGINE_KEY_HEADER,
        )
        assert rejected.status_code == 422
        accepted = await client.post(
            url,
            json={
                "events": [
                    {
                        "event_type": "engine.contract_mismatch",
                        "run_id": "run-1",
                        "attributes": {"operation": "POST /runs", "prompt": "secret prompt"},
                    }
                ]
            },
            headers=ENGINE_KEY_HEADER,
        )
        assert accepted.status_code == 202, accepted.text
        assert accepted.json() == {"accepted": 1}
    await writer.start()  # after the requests, as in the test above
    await writer.close()
    [event] = await stored(harness, "engine.contract_mismatch")
    assert (event.service, event.level, event.run_id) == ("hypothesis", "error", "run-1")
    assert event.attributes == {"operation": "POST /runs"}


def resource_sample(created_at: datetime, cpu: float, memory: float) -> MonitoringEvent:
    event = telemetry.build_event(
        "resource.sampled",
        service="platform-api",
        environment="test",
        worker_id="api-worker-test",
        attributes={"cpu_percent": cpu, "memory_percent": memory, "queue_depth": 2},
        created_at=created_at,
    )
    assert event is not None
    return MonitoringEvent(**event)


@pytest.mark.asyncio
async def test_metrics_average_resource_samples_and_feeds_hide_them(harness: Harness) -> None:
    end = datetime.now(UTC) - timedelta(seconds=45)
    start = end - timedelta(minutes=2)
    async with harness.factory() as db:
        db.add(
            MonitoringWorkerState(
                worker_id="api-worker-test",
                service="platform-api",
                environment="test",
                status="ready",
                started_at=start - timedelta(hours=1),
                heartbeat_at=datetime.now(UTC),
                stopped_at=None,
                persisted_watermark=end + timedelta(seconds=1),
                dropped_count=0,
            )
        )
        db.add_all(
            [
                resource_sample(start + timedelta(seconds=10), 10.0, 40.0),
                resource_sample(start + timedelta(seconds=40), 30.0, 60.0),
            ]
        )
        await db.commit()

    async with harness.client() as client:
        await login_admin(harness, client)
        response = await client.get(
            f"{BASE}/services/platform-api:test/metrics",
            params={"from": start.isoformat(), "to": end.isoformat(), "interval_seconds": 60},
        )
        assert response.status_code == 200, response.text
        data = response.json()["data"]
        first, second = data["points"]
        assert (first["cpu_percent"], first["memory_percent"], first["queue_depth"]) == (
            20.0,
            50.0,
            2.0,
        )
        assert second["cpu_percent"] is None
        assert data["metric_availability"]["cpu_percent"] == {
            "available": True,
            "reason_code": None,
            "source": "resource.sampled",
        }

        feed = await client.get(f"{BASE}/events")
        assert all(item["event_type"] != "resource.sampled" for item in feed.json()["data"])
        asked = await client.get(f"{BASE}/events", params={"event_type": "resource.sampled"})
        assert len(asked.json()["data"]) == 2


@pytest.fixture(autouse=True)
def _reset_sink():
    yield
    telemetry.set_sink(None)
