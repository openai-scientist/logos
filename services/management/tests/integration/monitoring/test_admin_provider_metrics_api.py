from datetime import UTC, datetime, timedelta
from uuid import uuid4

import pytest
from sqlalchemy import select

from management.core.telemetry import build_event
from management.identity.bootstrap_admin import bootstrap_admin
from management.identity.models import User
from management.monitoring.models import MonitoringEvent
from management.monitoring.router import admin_provider_metrics
from management.projects.models import Project
from management.research.models import CostEntry, ModelProfile
from management.workspace.models import AgentSession, Workspace
from management.workspace.record import append_record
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
        assert metrics["window"] == {
            "requests": 3,
            "failed": 1,
            "average_latency_ms": 150,
            "by_model": [{"label": "example/model", "requests": 3}],
        }


@pytest.mark.asyncio
async def test_provider_metrics_count_each_call_of_the_workspace_agents_once(
    harness: Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(admin_provider_metrics, "datetime", FixedClock)
    async with harness.client() as admin:
        await login(harness, admin, uid="admin", email="admin@example.com")
        await bootstrap_admin(
            "admin@example.com", settings=harness.settings, session_factory=harness.factory
        )
        turn = uuid4()
        yesterday, earlier = NOW - timedelta(days=1), NOW - timedelta(hours=1)
        async with harness.factory() as db, db.begin():
            owner = await db.scalar(select(User).where(User.email == "admin@example.com"))
            project = Project(
                id=uuid4(),
                name="Study",
                slug="study",
                owner_user_id=owner.id,
                tenant_id=owner.tenant_id,
                status="researching",
            )
            db.add(project)
            await db.flush()
            workspace = Workspace(id=uuid4(), project_id=project.id, kind="data", name="Data")
            db.add(workspace)
            db.add(
                ModelProfile(
                    role="stage",
                    provider="openai_compatible",
                    base_url="https://models.example.com/v1",
                    model="example/agent",
                )
            )
            await db.flush()
            # One turn waited for its researcher overnight: 4 calls yesterday, then 6 in all.
            db.add_all(
                CostEntry(
                    project_id=project.id,
                    source="workspace",
                    source_id=turn,
                    source_key=f"workspace:{turn}:{total}:assistant",
                    role="assistant",
                    model="example/agent",
                    input_tokens=10,
                    output_tokens=1,
                    occurred_at=at,
                )
                for total, at in ((4, yesterday), (6, earlier))
            )
            observed = build_event(
                "agent.turn.completed",
                service="platform-api",
                environment=harness.settings.app_env,
                worker_id="test-provider-worker",
                attributes={"model": "example/agent", "requests": 6, "model_ms": 5000.0},
                created_at=earlier,
            )
            db.add(MonitoringEvent(**observed))
            for reason in ("provider_unavailable", "cancelled"):
                row = await append_record(
                    db,
                    workspace.id,
                    kind="turn.finished",
                    payload={"reason": reason, "model": "example/agent", "status": "interrupted"},
                    actor_kind="agent",
                    actor_user_id=None,
                )
                row.created_at = earlier
            db.add_all(
                AgentSession(workspace_id=workspace.id, role=role, run_id=run, status=status)
                for role, run, status in (
                    ("assistant", "run-1", "running"),
                    ("critic", "run-1", "waiting_approval"),
                    ("assistant", "run-2", "waiting_approval"),
                    ("assistant", "run-3", "idle"),
                )
            )

        metrics = (await admin.get(METRICS)).json()["data"]
        assert [(p["requests"], p["successful_requests"]) for p in metrics["reliability"]] == [
            (4, 4),
            (3, 2),
        ]
        assert metrics["requests_today"] == 3
        assert metrics["failure_rate"] == pytest.approx(1 / 3)
        assert metrics["average_latency_ms"] == 2500
        assert metrics["by_model"] == [{"label": "example/agent", "requests": 3}]
        assert metrics["by_provider"] == [{"label": "models.example.com", "requests": 3}]
        assert metrics["by_capability"] == [{"label": "Agent turns", "requests": 3}]
        assert metrics["window"] == {
            "requests": 7,
            "failed": 1,
            "average_latency_ms": pytest.approx(5000 / 6),
            "by_model": [{"label": "example/agent", "requests": 7}],
        }

        overview = (
            await admin.get("/api/v1/admin/overview", params={"section": "overview"})
        ).json()
        runs = overview["data"]["metrics"]
        assert (runs["active_runs"]["value"], runs["waiting_runs"]["value"]) == (1, 1)
