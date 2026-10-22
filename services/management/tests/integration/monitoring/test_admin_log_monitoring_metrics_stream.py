import asyncio
import json
from datetime import UTC, datetime, timedelta
from uuid import uuid4

import pytest

from management.core.errors import APIError
from management.monitoring.models import MonitoringAlert, MonitoringWorkerState
from management.monitoring.router import admin_log_monitoring as router_module
from management.monitoring.router.admin_log_monitoring import stream_monitoring
from management.monitoring.stream import monitoring_changed
from tests.helpers.harness import Harness
from tests.helpers.monitoring import login_admin, request_event
from tests.integration.monitoring.test_admin_log_monitoring_stream import _request_for

SERVICE = "platform-api:test"
TIMEOUT = 5


@pytest.fixture(autouse=True)
def _fast(monkeypatch) -> None:
    monkeypatch.setattr(router_module, "COALESCE_SECONDS", 0)


async def _cookie(harness: Harness, client) -> str:
    await login_admin(harness, client)
    return client.cookies.get(harness.settings.session_cookie_name)


async def _open(harness: Harness, cookie: str, **params):
    query = {
        "service_id": SERVICE,
        "environment": None,
        "limit": 20,
        "offset": 0,
        "metrics_interval_seconds": None,
        "metrics_window_seconds": None,
        **params,
    }
    response = await stream_monitoring(_request_for(harness, cookie), **query)
    return response.body_iterator


async def _next(iterator) -> tuple[str, dict | None]:
    while True:
        raw = await asyncio.wait_for(anext(iterator), TIMEOUT)
        if raw.startswith(("retry:", ":")):
            continue
        fields = dict(line.split(": ", 1) for line in raw.strip().splitlines())
        return fields["event"], json.loads(fields["data"])


async def _until(iterator, name: str) -> dict:
    while True:
        event, payload = await _next(iterator)
        if event == name:
            return payload


async def _changed(harness: Harness, *rows) -> None:
    async with harness.factory() as db:
        harness.app.state.monitoring_hub.bind(db)
        for row in rows:
            await db.merge(row)
        monitoring_changed(db)
        await db.commit()


def _alert(**fields) -> MonitoringAlert:
    return MonitoringAlert(
        service_id=SERVICE,
        service="platform-api",
        environment="test",
        code="API_ERROR_RATE_HIGH",
        severity="warning",
        message="API error rate exceeded the configured threshold",
        details={},
        **fields,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("params", "code"),
    [
        ({"metrics_interval_seconds": 61}, "INVALID_METRICS_INTERVAL"),
        ({"metrics_window_seconds": 0}, "INVALID_METRICS_WINDOW"),
        (
            {"metrics_window_seconds": 86401, "metrics_interval_seconds": 900},
            "INVALID_METRICS_WINDOW",
        ),
        ({"metrics_window_seconds": 60 * 501}, "INVALID_METRICS_WINDOW"),
    ],
)
async def test_invalid_metrics_query_fails_setup(harness: Harness, params: dict, code: str) -> None:
    async with harness.client() as client:
        cookie = await _cookie(harness, client)
        with pytest.raises(APIError) as error:
            await _open(harness, cookie, **params)
    assert error.value.status_code == 422 and error.value.code == code


@pytest.mark.asyncio
async def test_initial_order_and_metrics_snapshot_shape(harness: Harness) -> None:
    async with harness.client() as client:
        cookie = await _cookie(harness, client)
        iterator = await _open(harness, cookie, metrics_window_seconds=600)
        try:
            names = []
            payloads = {}
            while "stream-ready" not in names:
                name, payload = await _next(iterator)
                names.append(name)
                payloads[name] = payload
            assert names == [
                "service-snapshot",
                "metrics-snapshot",
                "pipeline-status",
                "stream-ready",
            ]
            metrics = payloads["metrics-snapshot"]
            assert metrics["service_id"] == SERVICE and metrics["environment"] == "test"
            assert len(metrics["points"]) == 10
            point = metrics["points"][0]
            assert point["request_count"] == 0 and point["latency_sample_count"] == 0
            assert point["cpu_percent"] is None and point["queue_depth"] is None
            assert set(metrics["metric_availability"]) == {
                "request_rate_per_second",
                "error_rate_percent",
                "latency_ms",
                "cpu_percent",
                "memory_percent",
                "queue_depth",
            }
            assert metrics["metric_availability"]["cpu_percent"] == {
                "available": False,
                "reason_code": "SOURCE_NOT_CONFIGURED",
                "source": None,
            }
            assert payloads["stream-ready"]["metrics_service_id"] == SERVICE
        finally:
            await iterator.aclose()


@pytest.mark.asyncio
async def test_no_service_means_no_metrics_snapshot(harness: Harness) -> None:
    async with harness.client() as client:
        cookie = await _cookie(harness, client)
        iterator = await _open(harness, cookie, service_id=None)
        try:
            names = []
            while "stream-ready" not in names:
                names.append((await _next(iterator))[0])
            assert "metrics-snapshot" not in names
        finally:
            await iterator.aclose()


@pytest.mark.asyncio
async def test_resolved_alert_is_sent_once(harness: Harness) -> None:
    alert = _alert(id=uuid4(), status="active", started_at=datetime.now(UTC))
    async with harness.factory() as db:
        db.add(alert)
        await db.commit()
    async with harness.client() as client:
        cookie = await _cookie(harness, client)
        iterator = await _open(harness, cookie)
        try:
            initial = await _until(iterator, "alert-updated")
            assert initial["delivery"] == "live" and initial["item"]["id"] == str(alert.id)
            await _until(iterator, "stream-ready")

            alert.status = "resolved"
            alert.resolved_at = datetime.now(UTC) + timedelta(seconds=1)
            alert.active_key = None
            await _changed(harness, alert)
            resolved = await _until(iterator, "alert-updated")
            assert resolved["item"]["resolved_at"] is not None

            await _changed(harness)
            name, _ = await _next(iterator)
            while name != "pipeline-status":
                assert name != "alert-updated"
                name, _ = await _next(iterator)
        finally:
            await iterator.aclose()


@pytest.mark.asyncio
async def test_log_backlog_sends_refresh_without_partial_events(
    harness: Harness, monkeypatch
) -> None:
    monkeypatch.setattr(router_module, "LOG_BACKLOG_LIMIT", 2)
    async with harness.client() as client:
        cookie = await _cookie(harness, client)
        iterator = await _open(harness, cookie)
        try:
            await _until(iterator, "stream-ready")
            now = datetime.now(UTC)
            await _changed(
                harness,
                *(
                    request_event(
                        created_at=now + timedelta(seconds=i), status_code=200, duration_ms=5
                    )
                    for i in range(3)
                ),
            )
            name, payload = await _next(iterator)
            assert name == "refresh-required"
            assert payload == {
                "scope": "events",
                "service_id": SERVICE,
                "reason": "STREAM_BACKLOG",
                "message": payload["message"],
            }
            name, _ = await _next(iterator)
            assert name != "log-event"

            await _changed(harness)
            name, _ = await _next(iterator)
            assert name != "log-event"
        finally:
            await iterator.aclose()


@pytest.mark.asyncio
async def test_two_streams_share_one_metrics_query_per_second(
    harness: Harness, monkeypatch
) -> None:
    calls = 0
    real = router_module.build_service_metrics

    async def counting(*args, **kwargs):
        nonlocal calls
        calls += 1
        return await real(*args, **kwargs)

    monkeypatch.setattr(router_module, "build_service_metrics", counting)
    async with harness.client() as client:
        cookie = await _cookie(harness, client)
        first = await _open(harness, cookie)
        second = await _open(harness, cookie)
        try:
            await _until(first, "metrics-snapshot")
            await _until(second, "metrics-snapshot")
            assert calls == 1
        finally:
            await first.aclose()
            await second.aclose()


@pytest.mark.asyncio
async def test_rest_metrics_counts_and_null_when_unmeasured(harness: Harness) -> None:
    now = datetime.now(UTC)
    end = now.replace(second=0, microsecond=0) - timedelta(minutes=1)
    start = end - timedelta(minutes=5)
    async with harness.factory() as db:
        db.add(
            MonitoringWorkerState(
                worker_id="api-worker-test",
                service="platform-api",
                environment="test",
                status="ready",
                started_at=start - timedelta(hours=1),
                heartbeat_at=now,
                stopped_at=None,
                persisted_watermark=end + timedelta(seconds=1),
                dropped_count=0,
            )
        )
        db.add_all(
            [
                request_event(
                    created_at=start + timedelta(seconds=5), status_code=500, duration_ms=9
                ),
                request_event(
                    created_at=start + timedelta(seconds=6), status_code=200, duration_ms=3
                ),
            ]
        )
        await db.commit()
    async with harness.client() as client:
        await login_admin(harness, client)
        response = await client.get(
            f"/api/v1/admin/log-monitoring/services/{SERVICE}/metrics",
            params={"from": start.isoformat(), "to": end.isoformat()},
        )
        assert response.status_code == 200, response.text
        data = response.json()["data"]
        first = data["points"][0]
        assert (first["request_count"], first["error_count"], first["latency_sample_count"]) == (
            2,
            1,
            2,
        )
        assert first["latency_ms"] is None
        assert data["points"][1]["error_rate_percent"] is None
        assert data["metric_availability"]["latency_ms"]["reason_code"] == "INSUFFICIENT_SAMPLES"
        assert data["metric_availability"]["error_rate_percent"]["available"] is True

        events = await client.get(
            "/api/v1/admin/log-monitoring/events",
            params={
                "event_type": "http.request.completed",
                "source": "api",
                "from": start.isoformat(),
                "to": end.isoformat(),
            },
        )
        items = events.json()["data"]
        assert len(items) == 2
        assert {
            (item["event_type"], item["source"], json.dumps(item["attributes"])) for item in items
        } == {("http.request.completed", "api", "{}")}
        other = await client.get(
            "/api/v1/admin/log-monitoring/events",
            params={"source": "worker", "from": start.isoformat(), "to": end.isoformat()},
        )
        assert other.json()["data"] == []
