"""The alert webhook: the error-rate alert posts once, no URL sends nothing, and a slow or failing
webhook neither delays the caller nor leaks its URL into the log."""

import asyncio
import json
import logging
import time
from datetime import UTC, datetime, timedelta
from uuid import uuid4

import httpx
import pytest

from management.core.config import Settings
from management.monitoring import webhook as webhook_module
from management.monitoring.alerts import MonitoringAlertEvaluator
from management.monitoring.models import MonitoringEvent, MonitoringWorkerState
from management.monitoring.webhook import AlertWebhook
from tests.helpers.harness import Harness

URL = "https://hooks.example.com/services/T000/B000/secret-token-123"


async def seed_failing_traffic(harness: Harness) -> None:
    now = datetime.now(UTC)
    end = now - timedelta(seconds=45)
    start = end - timedelta(seconds=300)
    async with harness.factory() as db:
        db.add(
            MonitoringWorkerState(
                worker_id="alert-worker",
                service="platform-api",
                environment="test",
                status="ready",
                started_at=start - timedelta(minutes=1),
                heartbeat_at=now,
                stopped_at=None,
                persisted_watermark=end + timedelta(seconds=1),
                dropped_count=0,
            )
        )
        db.add_all(
            MonitoringEvent(
                id=uuid4(),
                event_type="http.request.completed",
                service="platform-api",
                environment="test",
                worker_id="alert-worker",
                level="error" if index < 4 else "info",
                message="request completed",
                status_code=503 if index < 4 else 200,
                duration_ms=25.0,
                attributes={},
                created_at=start + timedelta(seconds=10 + index * 10),
            )
            for index in range(20)
        )
        await db.commit()


def evaluator_for(harness: Harness, hook: AlertWebhook) -> MonitoringAlertEvaluator:
    return MonitoringAlertEvaluator(
        harness.factory,
        environment="test",
        threshold_percent=10,
        recovery_percent=5,
        minimum_samples=20,
        lookback_seconds=300,
        stale_allowance_seconds=45,
        alert_webhook=hook,
    )


@pytest.mark.asyncio
async def test_error_rate_alert_posts_once_with_no_content_but_the_facts(harness: Harness) -> None:
    await seed_failing_traffic(harness)
    seen: list[httpx.Request] = []

    def answer(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200)

    hook = AlertWebhook(URL, transport=httpx.MockTransport(answer))
    evaluator = evaluator_for(harness, hook)

    await evaluator.evaluate()
    await evaluator.evaluate()  # the alert is already open: no second post
    await hook.drain()

    assert len(seen) == 1
    body = json.loads(seen[0].content)
    assert set(body) == {"kind", "project_id", "stage_id", "time", "message"}
    assert body["kind"] == "API_ERROR_RATE_HIGH"
    assert "%" in body["message"]


@pytest.mark.asyncio
async def test_without_a_url_nothing_is_sent_and_nothing_fails(harness: Harness) -> None:
    await seed_failing_traffic(harness)
    seen: list[httpx.Request] = []

    def answer(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200)

    hook = AlertWebhook(None, transport=httpx.MockTransport(answer))

    await evaluator_for(harness, hook).evaluate()
    await hook.drain()

    assert not hook.enabled
    assert seen == []


@pytest.mark.asyncio
async def test_a_slow_webhook_does_not_delay_the_caller_and_its_url_stays_out_of_the_log(
    harness: Harness, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    await seed_failing_traffic(harness)
    monkeypatch.setattr(webhook_module, "WEBHOOK_TIMEOUT_SECONDS", 1.0)

    async def hang(request: httpx.Request) -> httpx.Response:
        await asyncio.sleep(30)
        return httpx.Response(200)

    hook = AlertWebhook(URL, transport=httpx.MockTransport(hang))
    caplog.set_level(logging.DEBUG)

    started = time.monotonic()
    await evaluator_for(harness, hook).evaluate()
    assert time.monotonic() - started < 0.9  # the evaluation did not wait for the post
    await hook.drain()

    assert "alert webhook was not sent" in caplog.text
    secret = Settings(_env_file=None, alert_webhook_url=URL, storage_backend="local")
    raw = secret.alert_webhook_url.get_secret_value()
    assert "secret-token-123" in raw  # positive control: the matcher finds the token when present
    assert "secret-token-123" not in caplog.text
    assert URL not in caplog.text
    assert URL not in repr(secret)


async def test_a_delivered_post_leaves_the_url_out_of_the_request_log(
    harness: Harness, caplog: pytest.LogCaptureFixture
) -> None:
    await seed_failing_traffic(harness)
    transport = httpx.MockTransport(lambda request: httpx.Response(200))
    hook = AlertWebhook(URL, transport=transport)
    caplog.set_level(logging.INFO, logger="httpx")

    await evaluator_for(harness, hook).evaluate()
    await hook.drain()
    async with httpx.AsyncClient(transport=transport) as client:
        await client.post("https://other.example.com/hook")

    assert "other.example.com" in caplog.text  # positive control: requests reach this log
    assert "secret-token-123" not in caplog.text
