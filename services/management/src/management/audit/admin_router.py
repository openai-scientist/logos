import asyncio
import time
from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta
from uuid import UUID

from fastapi import APIRouter, Depends, Header, Query, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from sqlalchemy import Select, and_, func, or_, select
from sqlalchemy.ext.asyncio import AsyncSession
from starlette.background import BackgroundTask

from management.audit import cursor
from management.audit.models import AuditEvent
from management.audit.projection import AuditItem, audit_items, sanitize_details
from management.audit.stream import AuditHub
from management.core.errors import APIError
from management.core.responses import ApiResponse, ErrorResponse, ok
from management.core.sessions import (
    Principal,
    get_principal,
    get_principal_without_touch,
    require_origin,
    require_platform_admin,
)
from management.core.sse import sse_event
from management.db.session import get_db
from management.identity.models import UserPlatformRole

router = APIRouter(prefix="/admin/audit-log", tags=["admin-audit-log"])

ADMIN_AUTH_ERRORS = {
    401: {
        "model": ErrorResponse,
        "description": "Session missing, expired, revoked, or suspended.",
    },
    403: {
        "model": ErrorResponse,
        "description": "Platform Admin role is required (ROLE_REQUIRED).",
    },
}


UNFILTERED: dict[str, object] = dict.fromkeys(
    ("project_id", "action", "resource_type", "actor_user_id", "request_id", "from", "to")
)


class AdminAuditItem(AuditItem):
    cursor: str


class AdminAuditPage(BaseModel):
    items: list[AdminAuditItem]
    next_before: str | None
    has_more: bool
    generated_at: datetime


def _filtered(query: Select, filters: dict[str, object]) -> Select:
    columns = {
        "project_id": AuditEvent.project_id,
        "action": AuditEvent.action,
        "resource_type": AuditEvent.resource_type,
        "actor_user_id": AuditEvent.actor_user_id,
        "request_id": AuditEvent.request_id,
    }
    for name, column in columns.items():
        if filters.get(name) is not None:
            query = query.where(column == filters[name])
    if filters.get("from") is not None:
        query = query.where(AuditEvent.created_at >= filters["from"])
    if filters.get("to") is not None:
        query = query.where(AuditEvent.created_at < filters["to"])
    return query


async def ensure_cursor_row(db: AsyncSession, created_at: datetime, event_id: UUID) -> None:
    """A cursor must name a retained row; a pruned one is expired, anything else forged."""
    row = await db.get(AuditEvent, event_id)
    if row is not None and cursor.as_utc(row.created_at) == created_at:
        return
    if row is None:
        oldest = await db.scalar(select(func.min(AuditEvent.created_at)))
        if oldest is not None and created_at < cursor.as_utc(oldest):
            raise APIError(409, "AUDIT_CURSOR_EXPIRED", "Audit cursor points to pruned history")
    raise APIError(422, "INVALID_AUDIT_CURSOR", "Audit cursor is invalid for this query")


def admin_items(
    items: list[AuditItem], rows: list[AuditEvent], filters: dict
) -> list[AdminAuditItem]:
    return [
        AdminAuditItem(
            **item.model_dump(exclude={"details"}),
            details=sanitize_details(item.details),
            cursor=cursor.encode(row.created_at, row.id, filters),
        )
        for item, row in zip(items, rows, strict=True)
    ]


@router.get(
    "/events",
    response_model=ApiResponse[AdminAuditPage],
    summary="List audit history",
    description=(
        "Platform Admin keyset history over all retained audit events, newest first. "
        "No default time window. `before` is a cursor from a previous page and is only "
        "valid with the same filters. `details` are sanitized. 409 AUDIT_CURSOR_EXPIRED is "
        "reserved for when audit retention prunes rows."
    ),
    responses={
        **ADMIN_AUTH_ERRORS,
        409: {"model": ErrorResponse, "description": "AUDIT_CURSOR_EXPIRED."},
        422: {
            "model": ErrorResponse,
            "description": "INVALID_TIME_RANGE, INVALID_AUDIT_CURSOR or INVALID_AUDIT_ACTION.",
        },
    },
)
async def list_admin_audit_events(
    project_id: UUID | None = None,
    action: str | None = Query(default=None, min_length=1, max_length=120),
    resource_type: str | None = Query(default=None, min_length=1, max_length=80),
    actor_user_id: UUID | None = None,
    request_id: str | None = Query(default=None, min_length=1, max_length=64),
    from_time: datetime | None = Query(
        default=None, alias="from", description="Inclusive lower bound with timezone."
    ),
    to_time: datetime | None = Query(
        default=None, alias="to", description="Exclusive upper bound with timezone."
    ),
    before: str | None = Query(default=None, description="Cursor of the last item seen."),
    limit: int = Query(default=50, ge=1, le=100),
    _: Principal = Depends(require_platform_admin),
    db: AsyncSession = Depends(get_db),
) -> ApiResponse[AdminAuditPage]:
    if (from_time is None) != (to_time is None):
        raise APIError(422, "INVALID_TIME_RANGE", "Send both 'from' and 'to' or neither")
    if from_time is not None and to_time is not None:
        if from_time.utcoffset() is None or to_time.utcoffset() is None:
            raise APIError(422, "INVALID_TIME_RANGE", "Time filters must include a timezone")
        if from_time >= to_time:
            raise APIError(422, "INVALID_TIME_RANGE", "The 'from' filter must be before 'to'")
    if action is not None:
        action = action.strip()
        if not action:
            raise APIError(422, "INVALID_AUDIT_ACTION", "Audit action cannot be blank")

    filters: dict[str, object] = {
        "project_id": project_id,
        "action": action,
        "resource_type": resource_type,
        "actor_user_id": actor_user_id,
        "request_id": request_id,
        "from": from_time.astimezone(UTC) if from_time else None,
        "to": to_time.astimezone(UTC) if to_time else None,
    }
    query = _filtered(select(AuditEvent), filters)
    if before is not None:
        at, event_id = cursor.decode(before, filters)
        await ensure_cursor_row(db, at, event_id)
        query = query.where(
            or_(
                AuditEvent.created_at < at,
                and_(AuditEvent.created_at == at, AuditEvent.id < event_id),
            )
        )
    rows = list(
        await db.scalars(
            query.order_by(AuditEvent.created_at.desc(), AuditEvent.id.desc()).limit(limit + 1)
        )
    )
    has_more = len(rows) > limit
    rows = rows[:limit]
    items = admin_items(await audit_items(db, rows), rows, filters)
    return ok(
        AdminAuditPage(
            items=items,
            next_before=items[-1].cursor if has_more else None,
            has_more=has_more,
            generated_at=datetime.now(UTC),
        )
    )


@router.get(
    "/events/{event_id}",
    response_model=ApiResponse[AdminAuditItem],
    summary="Get one audit event",
    responses={
        **ADMIN_AUTH_ERRORS,
        404: {"model": ErrorResponse, "description": "NOT_FOUND."},
    },
)
async def get_admin_audit_event(
    event_id: UUID,
    _: Principal = Depends(require_platform_admin),
    db: AsyncSession = Depends(get_db),
) -> ApiResponse[AdminAuditItem]:
    row = await db.get(AuditEvent, event_id)
    if row is None:
        raise APIError(404, "NOT_FOUND", "Audit event was not found")
    [item] = admin_items(await audit_items(db, [row]), [row], UNFILTERED)
    return ok(item)


AUDIT_LOOKBACK = timedelta(seconds=30)
BACKLOG_LIMIT = 500
KEEPALIVE_SECONDS = 15.0
AUTH_RECHECK_SECONDS = 15.0
COALESCE_SECONDS = 1.0
# Boundary id for an empty snapshot: sorts after every real row at the same instant.
BOUNDARY_ID = UUID(int=(1 << 128) - 1)


class _AuditFeed:
    """Per-stream position: last delivered key plus ids already sent inside the lookback."""

    def __init__(self, filters: dict[str, object]) -> None:
        self.filters = filters
        self.last: tuple[datetime, UUID] = (datetime.now(UTC), BOUNDARY_ID)
        self.sent: dict[UUID, datetime] = {}
        self.closed = False

    def cursor(self) -> str:
        return cursor.encode(*self.last, self.filters)

    def _resync(self, reason: str, message: str) -> list[str]:
        self.closed = True
        return [
            sse_event(
                "resync-required",
                {"reason": reason, "message": message, "latest_cursor": self.cursor()},
            )
        ]

    async def _items(self, db: AsyncSession, rows: list[AuditEvent]) -> list[AdminAuditItem]:
        return admin_items(await audit_items(db, rows), rows, self.filters)

    async def _move_to_newest(self, db: AsyncSession) -> None:
        newest = await db.scalar(
            _filtered(select(AuditEvent), self.filters)
            .order_by(AuditEvent.created_at.desc(), AuditEvent.id.desc())
            .limit(1)
        )
        self.last = (
            (cursor.as_utc(newest.created_at), newest.id)
            if newest is not None
            else (datetime.now(UTC), BOUNDARY_ID)
        )

    async def snapshot(self, db: AsyncSession, limit: int) -> list[str]:
        rows = list(
            await db.scalars(
                _filtered(select(AuditEvent), self.filters)
                .order_by(AuditEvent.created_at.desc(), AuditEvent.id.desc())
                .limit(limit + 1)
            )
        )
        has_more = len(rows) > limit
        rows = rows[:limit]
        generated_at = datetime.now(UTC)
        if rows:
            self.last = (cursor.as_utc(rows[0].created_at), rows[0].id)
        else:
            self.last = (generated_at, BOUNDARY_ID)
        self.sent = {row.id: cursor.as_utc(row.created_at) for row in rows}
        items = await self._items(db, rows)
        baseline = self.cursor()
        payload = {
            "items": [item.model_dump(mode="json") for item in items],
            "next_before": items[-1].cursor if has_more else None,
            "has_more": has_more,
            "baseline_cursor": baseline,
            "generated_at": generated_at,
        }
        return [sse_event("audit-snapshot", payload, event_id=baseline)]

    async def replay(self, db: AsyncSession, at: datetime, event_id: UUID) -> tuple[list[str], int]:
        row = await db.get(AuditEvent, event_id)
        if event_id != BOUNDARY_ID and (row is None or cursor.as_utc(row.created_at) != at):
            await self._move_to_newest(db)
            oldest = (
                None
                if row is not None
                else await db.scalar(select(func.min(AuditEvent.created_at)))
            )
            if oldest is not None and at < cursor.as_utc(oldest):
                return self._resync(
                    "CURSOR_EXPIRED", "Audit history before this cursor was pruned."
                ), 0
            return self._resync("CURSOR_INVALID", "Audit cursor does not match any event."), 0
        self.last = (at, event_id)
        self.sent = {event_id: at}
        messages = await self.deliver(db, "replay")
        return messages, 0 if self.closed else len(messages)

    async def deliver(self, db: AsyncSession, delivery: str) -> list[str]:
        """Rows inside the lookback that this stream has not sent yet, oldest first."""
        rows = list(
            await db.scalars(
                _filtered(select(AuditEvent), self.filters)
                .where(AuditEvent.created_at > self.last[0] - AUDIT_LOOKBACK)
                .order_by(AuditEvent.created_at.asc(), AuditEvent.id.asc())
                .limit(BACKLOG_LIMIT + 1 + len(self.sent))
            )
        )
        fresh = [row for row in rows if row.id not in self.sent]
        if len(fresh) > BACKLOG_LIMIT:
            await self._move_to_newest(db)
            return self._resync(
                "BACKLOG_LIMIT", "Too many audit events were missed; reload the audit feed."
            )
        for row in fresh:
            key = (cursor.as_utc(row.created_at), row.id)
            self.sent[row.id] = key[0]
            self.last = max(self.last, key)
        floor = self.last[0] - AUDIT_LOOKBACK
        self.sent = {key: at for key, at in self.sent.items() if at >= floor}
        return [
            sse_event(
                "audit-event",
                {"delivery": delivery, "cursor": item.cursor, "item": item.model_dump(mode="json")},
                event_id=item.cursor,
            )
            for item in await self._items(db, fresh)
        ]


async def _access_ended(request: Request, db: AsyncSession) -> str | None:
    try:
        principal = await get_principal_without_touch(request, db)
    except APIError as exc:
        return sse_event("session-ended", {"code": exc.code})
    if await db.get(UserPlatformRole, principal.user.id) is None:
        return sse_event("access-ended", {"code": "ROLE_REQUIRED"})
    return None


async def _next_wake(queue: asyncio.Queue[bool], timeout: float) -> bool | None:
    try:
        return await asyncio.wait_for(queue.get(), timeout=timeout)
    except TimeoutError:
        return None


@router.get(
    "/stream",
    response_class=StreamingResponse,
    summary="Stream audit events",
    description=(
        "Credentialed server-sent events. Without `after` the stream sends `audit-snapshot` "
        "(newest first); with `after` (or `Last-Event-ID`) it replays newer events oldest "
        "first, then `stream-ready`, then `audit-event` with `delivery: live` for committed "
        "rows. Delivery is at-least-once: deduplicate by `cursor`. Each query re-reads the "
        "last 30 seconds, so a transaction that keeps an audit row uncommitted for longer can "
        "be missed live; REST history always has it. `resync-required` closes the stream. "
        "Session and role are rechecked at least every 15 seconds."
    ),
    responses={
        200: {
            "description": "SSE stream of audit events.",
            "content": {"text/event-stream": {"schema": {"type": "string"}}},
        },
        **ADMIN_AUTH_ERRORS,
        422: {
            "model": ErrorResponse,
            "description": "INVALID_AUDIT_CURSOR, INVALID_AUDIT_ACTION or invalid filters.",
        },
        429: {"model": ErrorResponse, "description": "AUDIT_STREAM_LIMIT; see Retry-After."},
        503: {
            "model": ErrorResponse,
            "description": "AUDIT_STREAM_UNAVAILABLE; see Retry-After.",
        },
    },
)
async def stream_audit_log(
    request: Request,
    project_id: UUID | None = None,
    action: str | None = Query(default=None, min_length=1, max_length=120),
    resource_type: str | None = Query(default=None, min_length=1, max_length=80),
    actor_user_id: UUID | None = None,
    limit: int = Query(default=50, ge=1, le=100, description="Snapshot size only."),
    after: str | None = Query(default=None, description="Cursor of the last event received."),
    last_event_id: str | None = Header(default=None, alias="Last-Event-ID"),
) -> StreamingResponse:
    if request.headers.get("Origin") is not None:
        require_origin(request)
    if action is not None:
        action = action.strip()
        if not action:
            raise APIError(422, "INVALID_AUDIT_ACTION", "Audit action cannot be blank")
    filters = {
        **UNFILTERED,
        "project_id": project_id,
        "action": action,
        "resource_type": resource_type,
        "actor_user_id": actor_user_id,
    }
    raw_cursor = after or last_event_id
    resume = cursor.decode(raw_cursor, filters) if raw_cursor else None
    hub: AuditHub = request.app.state.audit_hub
    factory = request.app.state.session_factory
    async with factory() as db:
        principal = await get_principal(request, db)
        if await db.get(UserPlatformRole, principal.user.id) is None:
            raise APIError(403, "ROLE_REQUIRED", "Platform Admin role is required")
        user_id = principal.user.id
        await db.commit()
    try:
        # Reserve before the first query so nothing committed afterwards is missed.
        queue = await hub.reserve(user_id)
    except APIError:
        raise
    except Exception as exc:
        raise APIError(
            503,
            "AUDIT_STREAM_UNAVAILABLE",
            "Audit updates are temporarily unavailable",
            retry_after=5,
        ) from exc

    async def events() -> AsyncIterator[str]:
        feed = _AuditFeed(filters)
        async with hub.subscribe(user_id, queue):
            yield "retry: 3000\n\n"
            async with factory() as db:
                if resume is None:
                    messages, replayed = await feed.snapshot(db, limit), 0
                else:
                    messages, replayed = await feed.replay(db, *resume)
                await db.commit()
            for message in messages:
                yield message
            if feed.closed:
                return
            yield sse_event("stream-ready", {"cursor": feed.cursor(), "replayed": replayed})
            checked_at = queried_at = time.monotonic()
            while True:
                woke = await _next_wake(queue, KEEPALIVE_SECONDS)
                if woke is None:
                    yield ": keep-alive\n\n"
                elif woke is False:
                    if hub.closed:
                        return
                    try:
                        await hub.start()
                    except Exception:
                        return
                else:
                    pause = COALESCE_SECONDS - (time.monotonic() - queried_at)
                    if pause > 0:
                        await asyncio.sleep(pause)
                async with factory() as db:
                    ended = None
                    if time.monotonic() - checked_at >= AUTH_RECHECK_SECONDS:
                        ended = await _access_ended(request, db)
                        checked_at = time.monotonic()
                    messages = [ended] if ended else await feed.deliver(db, "live")
                    await db.commit()
                queried_at = time.monotonic()
                for message in messages:
                    yield message
                if ended or feed.closed:
                    return

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        # Frees the slot even when the body never starts (client gone before headers).
        background=BackgroundTask(hub.release, user_id, queue),
        headers={
            "Cache-Control": "no-cache, no-transform",
            "X-Accel-Buffering": "no",
            "Connection": "keep-alive",
        },
    )
