import pytest

from management.monitoring.events import (
    MonitoringTelemetry,
)

pytestmark = pytest.mark.unit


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
