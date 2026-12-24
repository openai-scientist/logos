from datetime import UTC, datetime
from types import SimpleNamespace

import pytest

from management.core.clock import as_utc
from management.monitoring.events import (
    MonitoringTelemetry,
    _bounded_text,
    _event_level,
    _safe_route,
)

pytestmark = pytest.mark.unit


def test_telemetry_text_routes_levels_and_datetimes_are_normalized():
    assert _bounded_text(" line\nwith\x00control ", 100) == "line withcontrol"
    assert _bounded_text("ééé", 3) == "é"
    assert _bounded_text(None, 10) is None
    assert _safe_route("/api/{id}") == "/api/{id}"
    assert _safe_route("/api/items?secret=1") == "[unmatched]"
    assert _safe_route("api/items") == "[unmatched]"
    assert _event_level(200) == "info"
    assert _event_level(404) == "warning"
    assert _event_level(503) == "error"
    naive = datetime(2026, 12, 5, 10, 0)
    aware = datetime(2026, 12, 5, 10, 0, tzinfo=UTC)
    assert as_utc(naive).tzinfo == UTC
    assert as_utc(aware) == aware
    assert as_utc(None) is None


def test_request_and_catalogue_events_are_queued_with_redaction_and_fixed_shapes():
    telemetry = MonitoringTelemetry(
        None,
        environment="prod\nsecret",
        queue_size=4,
    )
    assert telemetry.status == "unknown"
    telemetry.submit_request(
        request_id="request\n1",
        method="get",
        route_template="/runs/{run_id}",
        status_code=201,
        duration_ms=-1.234,
    )
    event = telemetry._queue.get_nowait()
    assert event["method"] == "GET"
    assert event["route"] == "/runs/{run_id}"
    assert event["request_id"] == "request 1"
    assert event["duration_ms"] == 0.0
    assert event["level"] == "info"
    assert event["environment"] == "prod secret"

    assert telemetry.submit_event(
        "engine.request.failed",
        attributes={"operation": "infer", "target": "model", "ignored": "x"},
    )
    event = telemetry._queue.get_nowait()
    assert event["event_type"] == "engine.request.failed"
    assert event["attributes"] == {"operation": "infer", "target": "model"}
    assert telemetry.submit_event("unknown.event") is False
    assert telemetry.queue_depth == 0


def test_queue_overflow_and_oversized_payloads_record_a_capture_gap():
    telemetry = MonitoringTelemetry(
        None,
        environment="test",
        max_event_bytes=30,
        queue_size=1,
    )
    telemetry.submit_request(
        request_id="r" * 100,
        method="GET",
        route_template="/a/very/long/route",
        status_code=500,
        duration_ms=1,
    )
    first = telemetry._queue.get_nowait()
    assert first["request_id"] is None
    assert first["route"] == "[omitted]"

    telemetry.submit_request(
        request_id="first",
        method="GET",
        route_template="/first",
        status_code=200,
        duration_ms=1,
    )
    telemetry.submit_request(
        request_id="second",
        method="GET",
        route_template="/second",
        status_code=200,
        duration_ms=1,
    )
    assert telemetry.status == "degraded"
    assert telemetry._dropped_count == 1
    gap = telemetry._pending_gap()
    assert gap.reason == "QUEUE_OVERFLOW"
    assert gap.started_at == gap.ended_at
    telemetry._clear_persisted_gap(gap)
    assert telemetry.status == "unknown"
    assert telemetry._pending_gap() is None


def test_resource_sampling_adds_queue_depth_and_storage_failures_are_non_fatal(monkeypatch):
    telemetry = MonitoringTelemetry(None, environment="test")
    monkeypatch.setattr(telemetry._resources, "sample", lambda: {"rss_bytes": 123})
    telemetry._sample_resources()
    sample = telemetry._queue.get_nowait()
    assert sample["event_type"] == "resource.sampled"
    assert sample["attributes"] == {"rss_bytes": 123, "queue_depth": 0}

    class BrokenFactory:
        def __call__(self):
            raise RuntimeError("storage unavailable")

    telemetry = MonitoringTelemetry(BrokenFactory(), environment="test")
    telemetry.submit_event("service.started", attributes={"version": "1"})
    event = telemetry._queue.get_nowait()
    import asyncio

    asyncio.run(telemetry._persist([event]))
    assert telemetry.status == "degraded"
    assert telemetry._dropped_count == 1
    asyncio.run(telemetry._register_worker())
    assert telemetry._dropped_count == 2
    assert asyncio.run(telemetry._cleanup_expired()) is True


@pytest.mark.asyncio
async def test_maintenance_lock_is_local_for_sqlite_and_uses_postgres_advisory_lock():
    telemetry = MonitoringTelemetry(None, environment="test")
    local_db = SimpleNamespace(bind=SimpleNamespace(dialect=SimpleNamespace(name="sqlite")))
    assert await telemetry._try_maintenance_lock(local_db)

    calls = []

    class Db:
        bind = SimpleNamespace(dialect=SimpleNamespace(name="postgresql"))

        async def execute(self, *args):
            calls.append(args)

    assert await telemetry._try_maintenance_lock(Db())
    assert "pg_advisory_xact_lock" in str(calls[0][0])


@pytest.mark.asyncio
async def test_persisted_events_update_the_watermark_and_clear_a_recorded_gap(monkeypatch):
    changed = []

    class Db:
        bind = None

        def __init__(self):
            self.added = []

        def begin(self):
            return self

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return None

        def add_all(self, values):
            self.added.extend(values)

        def add(self, value):
            self.added.append(value)

        async def execute(self, _query):
            return SimpleNamespace(rowcount=1)

    db = Db()

    class Factory:
        def __call__(self):
            return db

    monkeypatch.setattr("management.monitoring.events.monitoring_changed", changed.append)
    telemetry = MonitoringTelemetry(Factory(), environment="test")
    telemetry.submit_event("service.ready", attributes={"version": "1.0"})
    event = telemetry._queue.get_nowait()
    dropped_at = datetime.now(UTC)
    telemetry._note_drop(dropped_at, reason="STORE_UNAVAILABLE")
    await telemetry._persist([event])
    assert telemetry.status == "ready"
    assert telemetry._persisted_watermark == event["created_at"]
    assert telemetry._pending_gap() is None
    assert len(db.added) == 2
    assert changed
