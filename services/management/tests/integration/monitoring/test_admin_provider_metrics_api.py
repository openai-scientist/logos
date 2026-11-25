from datetime import UTC, datetime, timedelta

import pytest

from management.core.telemetry import build_event
from management.identity.bootstrap_admin import bootstrap_admin
from management.monitoring.models import MonitoringEvent
from management.monitoring.router import admin_provider_metrics
from tests.helpers.harness import Harness
from tests.helpers.identity import login

METRICS = "/api/v1/admin/providers/metrics"
NOW = datetime(2026, 11, 25, 12, 30, 15, tzinfo=UTC)


class FixedClock(datetime):
    @classmethod
    def now(cls, tz=None):
        return NOW.astimezone(tz)


@pytest.mark.asyncio
async def test_provider_metrics_count_observed_gateway_traffic_only(
    harness: Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(admin_provider_metrics, "datetime", FixedClock)
    async with harness.client() as admin, harness.client() as member:
        await login(harness, admin, uid="admin", email="admin@example.com")
        await bootstrap_admin(
            "admin@example.com", settings=harness.settings, session_factory=harness.factory
        )
        await login(harness, member, uid="member", email="member@example.com")
        assert (await member.get(METRICS)).status_code == 403
        empty = (await admin.get(METRICS)).json()["data"]
        assert empty["requests_today"] is None
        assert empty["observed_from"] is None
        assert empty["recent_requests"] == []

        async with harness.factory() as db, db.begin():
            for kind, at, status, elapsed, environment in (
                (
                    "provider.request.completed",
                    NOW - timedelta(minutes=2),
                    200,
                    100,
                    harness.settings.app_env,
                ),
                (
                    "provider.request.failed",
                    NOW - timedelta(minutes=2),
                    429,
                    300,
                    harness.settings.app_env,
                ),
                (
                    "provider.request.completed",
                    NOW - timedelta(days=1),
                    200,
                    50,
                    harness.settings.app_env,
                ),
                ("provider.request.completed", NOW, 200, 10, harness.settings.app_env),
                ("provider.request.completed", NOW - timedelta(minutes=2), 200, 10, "other"),
                ("api.exception", NOW - timedelta(minutes=2), 500, 10, harness.settings.app_env),
            ):
                observed = build_event(
                    kind,
                    service="platform-api",
                    environment=environment,
                    worker_id="test-provider-worker",
                    provider_id="models.example.com",
                    status_code=status,
                    duration_ms=elapsed,
                    attributes={"model": "example/model", "api_key": "secret"},
                    created_at=at,
                )
                assert observed is not None
                assert "api_key" not in observed["attributes"]
                db.add(MonitoringEvent(**observed))

        response = await admin.get(METRICS)
        assert response.status_code == 200, response.text
        metrics = response.json()["data"]
        assert metrics["requests_today"] == 2
        assert metrics["average_latency_ms"] == 200
        assert metrics["failure_rate"] == 0.5
        assert [point["successful_requests"] for point in metrics["reliability"]] == [1, 1]
        assert metrics["recent_requests"] == [{"start": "2026-11-25T12:28:00Z", "requests": 2}]
        assert metrics["by_provider"] == [{"label": "models.example.com", "requests": 2}]
        assert metrics["by_model"] == [{"label": "example/model", "requests": 2}]
        assert metrics["by_capability"] == [{"label": "Chat completions", "requests": 2}]
