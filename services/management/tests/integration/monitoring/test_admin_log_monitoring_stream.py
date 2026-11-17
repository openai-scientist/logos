import asyncio
from datetime import UTC, datetime

import pytest
from sqlalchemy import select

from management.core.security import token_digest
from management.identity.models import AuthSession, User, UserPlatformRole
from management.monitoring.router.admin_log_monitoring import stream_monitoring
from management.monitoring.stream import monitoring_changed
from tests.helpers.harness import Harness
from tests.helpers.monitoring import login_admin, request_event, request_for


@pytest.mark.asyncio
async def test_monitoring_stream_sends_snapshot_committed_events_and_access_end(
    harness: Harness,
) -> None:
    async with harness.client() as client:
        await login_admin(harness, client)
        cookie = client.cookies.get(harness.settings.session_cookie_name)
        assert cookie
        response = await stream_monitoring(
            request_for(harness, cookie),
            service_id=None,
            environment="test",
            limit=20,
            offset=0,
            metrics_interval_seconds=None,
            metrics_window_seconds=None,
        )
        async with harness.factory() as db:
            auth_session = await db.scalar(
                select(AuthSession).where(AuthSession.token_digest == token_digest(cookie))
            )
            assert auth_session is not None
            session_id = auth_session.id
            idle_expires_at = auth_session.idle_expires_at
        iterator = response.body_iterator
        try:
            assert await asyncio.wait_for(anext(iterator), 1) == "retry: 3000\n\n"
            snapshot = await asyncio.wait_for(anext(iterator), 1)
            assert "event: service-snapshot" in snapshot
            async with harness.factory() as db:
                auth_session = await db.get(AuthSession, session_id)
                assert auth_session is not None
                assert auth_session.idle_expires_at == idle_expires_at
            pipeline = await asyncio.wait_for(anext(iterator), 1)
            assert "event: pipeline-status" in pipeline
            assert '"audit_pipeline_status":"unknown"' in pipeline
            ready = await asyncio.wait_for(anext(iterator), 1)
            assert "event: stream-ready" in ready
            assert '"metrics_service_id":null' in ready

            event = request_event(created_at=datetime.now(UTC), status_code=503, duration_ms=25.0)
            async with harness.factory() as db:
                hub = harness.app.state.monitoring_hub
                hub.bind(db)
                db.add(event)
                monitoring_changed(db)
                await db.commit()

            streamed = await asyncio.wait_for(anext(iterator), 3)
            assert "event: log-event" in streamed
            assert '"delivery":"live"' in streamed
            assert f'"item":{{"id":"{event.id}"' in streamed

            async with harness.factory() as db:
                user = await db.scalar(
                    select(User).where(User.email == "log-monitoring-admin@example.com")
                )
                assert user is not None
                role = await db.scalar(
                    select(UserPlatformRole).where(UserPlatformRole.user_id == user.id)
                )
                assert role is not None
                await db.delete(role)
                hub.bind(db)
                monitoring_changed(db)
                await db.commit()
            while True:
                message = await asyncio.wait_for(anext(iterator), 3)
                if "event: access-ended" in message:
                    assert '"code":"ROLE_REQUIRED"' in message
                    break
        finally:
            await iterator.aclose()
