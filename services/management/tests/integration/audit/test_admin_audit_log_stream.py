import asyncio
import json
from datetime import UTC, datetime, timedelta
from uuid import uuid4

import pytest
from sqlalchemy import select
from starlette.requests import Request

from management.audit import admin_router, cursor
from management.audit.admin_router import UNFILTERED, stream_audit_log
from management.audit.models import AuditEvent
from management.audit.service import record_audit
from management.core.errors import APIError
from management.identity.models import User, UserPlatformRole
from tests.helpers.harness import Harness
from tests.helpers.identity import login
from tests.helpers.monitoring import ADMIN_EMAIL, login_admin

TIMEOUT = 10


@pytest.fixture(autouse=True)
def _fast_stream(monkeypatch) -> None:
    monkeypatch.setattr(admin_router, "COALESCE_SECONDS", 0)


def _request(harness: Harness, cookie: str, headers: list | None = None) -> Request:
    return Request(
        {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": "GET",
            "scheme": "http",
            "path": "/api/v1/admin/audit-log/stream",
            "raw_path": b"/api/v1/admin/audit-log/stream",
            "query_string": b"",
            "headers": [
                (b"origin", b"http://localhost:3000"),
                (b"cookie", f"{harness.settings.session_cookie_name}={cookie}".encode()),
                *(headers or []),
            ],
            "client": ("127.0.0.1", 12345),
            "server": ("localhost", 3000),
            "app": harness.app,
            "state": {},
        }
    )


async def _open(harness: Harness, client, *, logged_in: bool = False, **params):
    if not logged_in:
        await login_admin(harness, client)
    cookie = client.cookies.get(harness.settings.session_cookie_name)
    query = {
        "project_id": None,
        "action": "test.action",
        "resource_type": None,
        "actor_user_id": None,
        "limit": 50,
        "after": None,
        "last_event_id": None,
        **params,
    }
    response = await stream_audit_log(_request(harness, cookie), **query)
    return response.body_iterator


async def _next(iterator) -> tuple[str, dict | None, str | None]:
    raw = await asyncio.wait_for(anext(iterator), TIMEOUT)
    if raw.startswith(":") or raw.startswith("retry:"):
        return raw.strip(), None, None
    fields = dict(line.split(": ", 1) for line in raw.strip().splitlines())
    return fields["event"], json.loads(fields["data"]), fields.get("id")


async def _record(harness: Harness, *, action: str = "test.action", **fields) -> AuditEvent:
    async with harness.factory() as db:
        record_audit(
            db,
            actor_user_id=None,
            action=action,
            resource_type="test",
            resource_id="1",
            **fields,
        )
        await db.flush()
        event = await db.scalar(
            select(AuditEvent)
            .where(AuditEvent.action == action)
            .order_by(AuditEvent.created_at.desc())
            .limit(1)
        )
        await db.commit()
        return event


async def _seed(harness: Harness, *events: AuditEvent) -> None:
    async with harness.factory() as db:
        db.add_all(events)
        await db.commit()


def _event(created_at: datetime, action: str = "test.action") -> AuditEvent:
    return AuditEvent(
        id=uuid4(),
        actor_user_id=None,
        action=action,
        resource_type="test",
        resource_id="1",
        created_at=created_at,
        details={},
    )


@pytest.mark.asyncio
async def test_empty_snapshot_then_live_committed_event(harness: Harness) -> None:
    async with harness.client() as client:
        iterator = await _open(harness, client)
        try:
            assert (await _next(iterator))[0] == "retry: 3000"
            name, snapshot, event_id = await _next(iterator)
            assert name == "audit-snapshot"
            assert snapshot["items"] == [] and snapshot["has_more"] is False
            assert event_id == snapshot["baseline_cursor"]
            name, ready, _ = await _next(iterator)
            assert name == "stream-ready" and ready["replayed"] == 0

            async with harness.factory() as db:
                record_audit(
                    db, actor_user_id=None, action="test.action", resource_type="t", resource_id="r"
                )
                await db.rollback()
            event = await _record(harness, details={"password": "x", "role": "member"})
            await _record(harness, action="other.action")

            name, payload, event_id = await _next(iterator)
            assert name == "audit-event"
            assert payload["delivery"] == "live"
            assert payload["item"]["id"] == str(event.id)
            assert payload["item"]["details"] == {"role": "member"}
            assert event_id == payload["cursor"]
        finally:
            await iterator.aclose()


@pytest.mark.asyncio
async def test_filtered_snapshot_newest_first_with_rest_paging_cursor(harness: Harness) -> None:
    now = datetime.now(UTC)
    rows = [_event(now - timedelta(minutes=index)) for index in range(3)]
    await _seed(harness, *rows, _event(now, action="other.action"))
    async with harness.client() as client:
        iterator = await _open(harness, client, limit=2)
        try:
            await _next(iterator)
            _, snapshot, _ = await _next(iterator)
            assert [item["id"] for item in snapshot["items"]] == [str(rows[0].id), str(rows[1].id)]
            assert snapshot["has_more"] is True
            assert snapshot["baseline_cursor"] == snapshot["items"][0]["cursor"]

            page = await client.get(
                "/api/v1/admin/audit-log/events",
                params={"action": "test.action", "before": snapshot["next_before"]},
            )
            assert [item["id"] for item in page.json()["data"]["items"]] == [str(rows[2].id)]
        finally:
            await iterator.aclose()


@pytest.mark.asyncio
async def test_replay_after_cursor_then_ready(harness: Harness) -> None:
    now = datetime.now(UTC)
    first, second, third = (_event(now - timedelta(seconds=90 - index)) for index in range(3))
    await _seed(harness, first, second, third)
    after = cursor.encode(first.created_at, first.id, {**UNFILTERED, "action": "test.action"})
    async with harness.client() as client:
        iterator = await _open(harness, client, after=after)
        try:
            await _next(iterator)
            replayed = [await _next(iterator) for _ in range(2)]
            assert [payload["item"]["id"] for _, payload, _ in replayed] == [
                str(second.id),
                str(third.id),
            ]
            assert {payload["delivery"] for _, payload, _ in replayed} == {"replay"}
            name, ready, _ = await _next(iterator)
            assert name == "stream-ready" and ready["replayed"] == 2
        finally:
            await iterator.aclose()


@pytest.mark.asyncio
async def test_late_commit_with_older_created_at_is_still_delivered(harness: Harness) -> None:
    now = datetime.now(UTC)
    newer = _event(now)
    await _seed(harness, newer)
    async with harness.client() as client:
        iterator = await _open(harness, client)
        try:
            await _next(iterator)
            await _next(iterator)
            await _next(iterator)
            late = _event(now - timedelta(seconds=5))
            await _seed(harness, late)
            async with harness.factory() as db:
                db.add(_event(now + timedelta(seconds=1), action="noise"))
                record_audit(
                    db, actor_user_id=None, action="noise", resource_type="t", resource_id="r"
                )
                await db.commit()
            harness.app.state.audit_hub.wake()
            name, payload, _ = await _next(iterator)
            assert name == "audit-event" and payload["item"]["id"] == str(late.id)
        finally:
            await iterator.aclose()


@pytest.mark.asyncio
async def test_invalid_and_expired_cursors(harness: Harness) -> None:
    filters = {**UNFILTERED, "action": "test.action"}
    await _seed(harness, _event(datetime.now(UTC) - timedelta(days=1)))
    async with harness.client() as client:
        with pytest.raises(APIError) as error:
            await _open(harness, client, after="garbage")
        assert error.value.code == "INVALID_AUDIT_CURSOR"

        forged = cursor.encode(datetime.now(UTC), uuid4(), filters)
        iterator = await _open(harness, client, logged_in=True, after=forged)
        await _next(iterator)
        name, payload, _ = await _next(iterator)
        assert name == "resync-required" and payload["reason"] == "CURSOR_INVALID"
        assert payload["latest_cursor"]
        with pytest.raises(StopAsyncIteration):
            await anext(iterator)

        expired = cursor.encode(datetime.now(UTC) - timedelta(days=30), uuid4(), filters)
        iterator = await _open(harness, client, logged_in=True, after=expired)
        await _next(iterator)
        name, payload, _ = await _next(iterator)
        assert name == "resync-required" and payload["reason"] == "CURSOR_EXPIRED"
        await iterator.aclose()


@pytest.mark.asyncio
async def test_backlog_over_limit_requires_resync(harness: Harness, monkeypatch) -> None:
    monkeypatch.setattr(admin_router, "BACKLOG_LIMIT", 2)
    now = datetime.now(UTC)
    rows = [_event(now - timedelta(seconds=60 - index)) for index in range(4)]
    await _seed(harness, *rows)
    after = cursor.encode(rows[0].created_at, rows[0].id, {**UNFILTERED, "action": "test.action"})
    async with harness.client() as client:
        iterator = await _open(harness, client, after=after)
        await _next(iterator)
        name, payload, _ = await _next(iterator)
        assert name == "resync-required" and payload["reason"] == "BACKLOG_LIMIT"
        await iterator.aclose()


@pytest.mark.asyncio
async def test_role_removed_mid_stream_ends_access(harness: Harness, monkeypatch) -> None:
    monkeypatch.setattr(admin_router, "AUTH_RECHECK_SECONDS", 0)
    async with harness.client() as client:
        iterator = await _open(harness, client)
        try:
            for _ in range(3):
                await _next(iterator)
            async with harness.factory() as db:
                user = await db.scalar(select(User).where(User.email == ADMIN_EMAIL))
                role = await db.get(UserPlatformRole, user.id)
                await db.delete(role)
                await db.commit()
            await _record(harness)
            name, payload, _ = await _next(iterator)
            assert name == "access-ended" and payload == {"code": "ROLE_REQUIRED"}
        finally:
            await iterator.aclose()


@pytest.mark.asyncio
async def test_lost_listener_reconnects_and_queries(harness: Harness) -> None:
    async with harness.client() as client:
        iterator = await _open(harness, client)
        try:
            for _ in range(3):
                await _next(iterator)
            async with harness.factory() as db:
                db.add(_event(datetime.now(UTC)))
                await db.commit()
            harness.app.state.audit_hub._signal_all(connected=False)
            name, payload, _ = await _next(iterator)
            assert name == "audit-event" and payload["delivery"] == "live"
        finally:
            await iterator.aclose()


@pytest.mark.asyncio
async def test_setup_rejects_non_admin_and_stream_limit(harness: Harness) -> None:
    async with harness.client() as member:
        await login(harness, member, uid="member", email="audit-stream-member@example.com")
        cookie = member.cookies.get(harness.settings.session_cookie_name)
        with pytest.raises(APIError) as error:
            await stream_audit_log(
                _request(harness, cookie),
                project_id=None,
                action=None,
                resource_type=None,
                actor_user_id=None,
                limit=50,
                after=None,
                last_event_id=None,
            )
        assert error.value.code == "ROLE_REQUIRED"

    async with harness.client() as client:
        iterators = [await _open(harness, client, logged_in=index > 0) for index in range(2)]
        with pytest.raises(APIError) as error:
            await _open(harness, client, logged_in=True)
        assert error.value.status_code == 429 and error.value.code == "AUDIT_STREAM_LIMIT"
        for iterator in iterators:
            await iterator.aclose()


@pytest.mark.asyncio
async def test_last_event_id_header_resumes_when_after_missing(harness: Harness) -> None:
    now = datetime.now(UTC)
    first, second = _event(now - timedelta(seconds=40)), _event(now - timedelta(seconds=5))
    await _seed(harness, first, second)
    after = cursor.encode(first.created_at, first.id, {**UNFILTERED, "action": "test.action"})
    async with harness.client() as client:
        iterator = await _open(harness, client, last_event_id=after)
        try:
            await _next(iterator)
            _, payload, _ = await _next(iterator)
            assert payload["delivery"] == "replay" and payload["item"]["id"] == str(second.id)
        finally:
            await iterator.aclose()


@pytest.mark.asyncio
async def test_unstarted_stream_releases_its_slot(harness: Harness) -> None:
    async with harness.client() as client:
        await login_admin(harness, client)
        cookie = client.cookies.get(harness.settings.session_cookie_name)
        hub = harness.app.state.audit_hub
        for _ in range(3):
            response = await stream_audit_log(
                _request(harness, cookie),
                project_id=None,
                action=None,
                resource_type=None,
                actor_user_id=None,
                limit=50,
                after=None,
                last_event_id=None,
            )
            await response.body_iterator.aclose()
            await response.background()
        assert not hub._subscribers
