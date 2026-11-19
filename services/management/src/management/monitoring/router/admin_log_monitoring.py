import asyncio
import time
from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta
from typing import Literal
from uuid import UUID

from fastapi import APIRouter, Depends, Path, Query, Request
from fastapi.responses import StreamingResponse
from sqlalchemy import and_, func, or_, select
from sqlalchemy.ext.asyncio import AsyncSession
from starlette.background import BackgroundTask

from management.access.service import require_platform_admin
from management.audit.service import record_audit
from management.core.errors import APIError
from management.core.responses import ApiResponse, ErrorResponse, ok, paginated
from management.core.sessions import (
    Principal,
    get_principal,
    get_principal_without_touch,
    require_active_csrf,
    require_origin,
)
from management.core.sse import sse_event as _sse_event
from management.core.telemetry import SAMPLE_EVENT_TYPES
from management.db.session import get_db
from management.identity.models import UserPlatformRole
from management.monitoring.metrics_cache import MetricsSnapshotCache
from management.monitoring.models import MonitoringAlert, MonitoringEvent
from management.monitoring.queries import (
    P95_MIN_SAMPLES,
    SERVICE_CODE,
    event_filters,
    event_to_public,
)
from management.monitoring.schemas.admin_log_monitoring import (
    LogEventDetail,
    LogEventOut,
    MonitoringAlertOut,
    MonitoringServiceOut,
    ServiceMetricsData,
)
from management.monitoring.service import (
    _alert_out,
    _as_utc,
    _event_out,
    _pipeline_status,
    _resolve_service,
    _service_item,
    _validate_window,
    build_service_metrics,
)
from management.monitoring.stream import MonitoringHub, monitoring_changed

router = APIRouter(prefix="/admin/log-monitoring", tags=["admin-log-monitoring"])


MAX_POINTS = 500


VALID_INTERVALS = {60, 300, 900}


REQUEST_LATENCY_MIN_SAMPLES = P95_MIN_SAMPLES


ADMIN_AUTH_ERRORS = {
    401: {
        "model": ErrorResponse,
        "description": "Session missing, expired, revoked, or suspended.",
    },
    403: {
        "model": ErrorResponse,
        "description": "Platform Admin role or required origin/CSRF check failed.",
    },
}


READ_ERROR_RESPONSES = {
    **ADMIN_AUTH_ERRORS,
    422: {
        "model": ErrorResponse,
        "description": "Query parameters or time range are invalid or over the documented limit.",
    },
    429: {
        "model": ErrorResponse,
        "description": "Request rate or stream connection limit exceeded; see Retry-After.",
    },
    503: {
        "model": ErrorResponse,
        "description": "Monitoring data or stream is temporarily unavailable.",
    },
}


@router.get(
    "/services",
    response_model=ApiResponse[list[MonitoringServiceOut]],
    summary="List measured monitoring services",
    description=(
        "Returns the measured Platform API service for the current APP_ENV, with total-before-page "
        "pagination. Other environments return an empty page. Missing metrics remain null and "
        "include availability metadata. Requires a Platform Admin session."
    ),
    responses=READ_ERROR_RESPONSES,
)
async def list_monitoring_services(
    request: Request,
    environment: str | None = Query(
        default=None, max_length=20, description="Environment name; defaults to APP_ENV."
    ),
    limit: int = Query(default=20, ge=1, le=100, description="Maximum services returned per page."),
    offset: int = Query(default=0, ge=0, description="Number of services skipped before the page."),
    _: Principal = Depends(require_platform_admin),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[list[MonitoringServiceOut]]:
    settings = request.app.state.settings
    selected_environment = environment or settings.app_env
    if selected_environment != settings.app_env:
        return paginated([], total=0, limit=limit, offset=offset)
    item = await _service_item(
        db,
        environment=selected_environment,
        now=datetime.now(UTC),
        health_rules_enabled=(settings.monitoring_error_rate_alert_threshold_percent is not None),
        health_minimum_samples=settings.monitoring_error_rate_alert_min_samples,
        health_threshold_percent=settings.monitoring_error_rate_alert_threshold_percent,
    )
    rows = [item][offset : offset + limit]
    return paginated(rows, total=1, limit=limit, offset=offset)


@router.get(
    "/events",
    response_model=ApiResponse[list[LogEventOut]],
    summary="Search sanitized monitoring events",
    description=(
        "Filters technical events by environment, severity, safe text, or exact correlation IDs. "
        "The default window is the previous 90 minutes; maximum is 14 days. Results sort by "
        "created_at descending then stable event ID descending. Pagination total is counted after "
        "filters and before the page. Requires a Platform Admin session."
    ),
    responses={
        **READ_ERROR_RESPONSES,
        404: {"model": ErrorResponse, "description": "Service ID is unknown."},
    },
)
async def list_monitoring_events(
    request: Request,
    service_id: str | None = Query(
        default=None, max_length=160, description="Optional stable service ID."
    ),
    environment: str | None = Query(
        default=None, max_length=20, description="Environment name; defaults to APP_ENV."
    ),
    level: Literal["DEBUG", "INFO", "WARN", "ERROR"] | None = Query(
        default=None, description="Exact event severity."
    ),
    q: str | None = Query(
        default=None,
        max_length=200,
        description="Case-insensitive search over sanitized message and safe correlation fields.",
    ),
    request_id: str | None = Query(
        default=None, max_length=64, description="Exact request ID filter."
    ),
    trace_id: str | None = Query(default=None, max_length=64, description="Exact trace ID filter."),
    project_id: str | None = Query(
        default=None, max_length=64, description="Exact project ID filter."
    ),
    run_id: str | None = Query(default=None, max_length=64, description="Exact run ID filter."),
    event_type: str | None = Query(
        default=None, max_length=48, description="Exact event type, e.g. http.request.completed."
    ),
    source: str | None = Query(
        default=None, max_length=64, description="Exact emitting component, e.g. api."
    ),
    from_time: datetime | None = Query(
        default=None, alias="from", description="Inclusive ISO-8601 start; provide with to."
    ),
    to_time: datetime | None = Query(
        default=None, alias="to", description="Exclusive ISO-8601 end; provide with from."
    ),
    limit: int = Query(default=20, ge=1, le=100, description="Maximum events returned per page."),
    offset: int = Query(
        default=0, ge=0, description="Number of filtered events skipped before the page."
    ),
    _: Principal = Depends(require_platform_admin),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[list[LogEventOut]]:
    default_environment = request.app.state.settings.app_env
    selected_environment = environment or default_environment
    if service_id:
        selected_environment = _resolve_service(service_id, environment)
    start, end = _validate_window(
        from_time,
        to_time,
        now=datetime.now(UTC),
        default_seconds=90 * 60,
    )
    term = q.strip() if q and q.strip() else None
    filters = event_filters(
        environment=selected_environment,
        service_id=service_id,
        level=level,
        q=term,
        request_id=request_id,
        trace_id=trace_id,
        project_id=project_id,
        run_id=run_id,
        start=start,
        end=end,
        event_type=event_type,
        source=source,
    )
    query = select(MonitoringEvent).where(*filters)
    total = int(await db.scalar(select(func.count()).select_from(query.subquery())) or 0)
    rows = list(
        (
            await db.scalars(
                query.order_by(MonitoringEvent.created_at.desc(), MonitoringEvent.id.desc())
                .limit(limit)
                .offset(offset)
            )
        ).all()
    )
    return paginated(
        [_event_out(event) for event in rows],
        total=total,
        limit=limit,
        offset=offset,
    )


@router.get(
    "/events/{event_id}",
    response_model=ApiResponse[LogEventDetail],
    summary="Get sanitized monitoring event detail",
    description=(
        "Returns allowlisted event fields and a sanitized payload object; request bodies, "
        "headers, query values, prompts, credentials, and raw exception traces are not exposed. "
        "Requires a Platform Admin session."
    ),
    responses={
        **ADMIN_AUTH_ERRORS,
        404: {"model": ErrorResponse, "description": "Event ID was not found or has expired."},
        422: {"model": ErrorResponse, "description": "Event ID is not a valid UUID."},
    },
)
async def get_monitoring_event(
    event_id: UUID = Path(description="Stable UUID of a retained monitoring event."),
    _: Principal = Depends(require_platform_admin),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[LogEventDetail]:
    event = await db.get(MonitoringEvent, event_id)
    if event is None:
        raise APIError(404, "NOT_FOUND", "Monitoring event was not found")
    public = event_to_public(event, environment=event.environment)
    return ok(LogEventDetail.model_validate(public))


@router.get(
    "/services/{service_id}/metrics",
    response_model=ApiResponse[ServiceMetricsData],
    summary="Get measured service request trends",
    description=(
        "Aggregates persisted request events into interval buckets. The default window is 90 "
        "minutes ending 45 seconds before now; intervals are 60, 300, or 900 seconds and at most "
        "500 points are returned. Request rate uses event count/window duration, errors are "
        "statuses >= 500, and p95 uses nearest-rank with at least 20 latency samples. At most "
        "100,000 request observations are read; exceeding that cap makes values unavailable. "
        "Requires a Platform Admin session."
    ),
    responses={
        **READ_ERROR_RESPONSES,
        404: {"model": ErrorResponse, "description": "Service ID is unknown."},
    },
)
async def get_service_metrics(
    request: Request,
    service_id: str = Path(description="Stable service ID, e.g. platform-api:local."),
    from_time: datetime | None = Query(
        default=None, alias="from", description="Inclusive ISO-8601 start; provide with to."
    ),
    to_time: datetime | None = Query(
        default=None, alias="to", description="Exclusive ISO-8601 end; provide with from."
    ),
    interval_seconds: int = Query(
        default=60, ge=1, le=3600, description="Allowed values: 60, 300, or 900 seconds."
    ),
    _: Principal = Depends(require_platform_admin),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[ServiceMetricsData]:
    environment = _resolve_service(service_id)
    if interval_seconds not in VALID_INTERVALS:
        raise APIError(422, "INVALID_INTERVAL", "Interval must be 60, 300, or 900 seconds")
    now = datetime.now(UTC)
    start, end = _validate_window(
        from_time,
        to_time,
        now=now,
        default_seconds=90 * 60,
        stale_allowance_seconds=45,
    )
    if (end - start).total_seconds() / interval_seconds > MAX_POINTS:
        raise APIError(422, "POINT_LIMIT_EXCEEDED", f"Metrics are limited to {MAX_POINTS} points")
    return ok(
        await build_service_metrics(
            db,
            service_id=service_id,
            environment=environment,
            start=start,
            end=end,
            interval_seconds=interval_seconds,
            now=now,
        )
    )


LOG_BACKLOG_LIMIT = 100
ALERT_SCAN_LIMIT = 100
# Longer than any pass gap (keep-alive 15 s) plus commit lag, so no resolve is skipped.
ALERT_RESOLVED_LOOKBACK = timedelta(minutes=5)
KEEPALIVE_SECONDS = 15.0
COALESCE_SECONDS = 1.0
DEFAULT_METRICS_INTERVAL = 60
DEFAULT_METRICS_WINDOW = 90 * 60
MAX_METRICS_WINDOW = 24 * 60 * 60
METRICS_STALE_ALLOWANCE = 45


def _metrics_query(interval: int | None, window: int | None) -> tuple[int, int]:
    """Stream-specific metrics validation; REST metrics keep their own error codes."""
    interval = DEFAULT_METRICS_INTERVAL if interval is None else interval
    window = DEFAULT_METRICS_WINDOW if window is None else window
    if interval not in VALID_INTERVALS:
        raise APIError(
            422, "INVALID_METRICS_INTERVAL", "metrics_interval_seconds must be 60, 300, or 900"
        )
    if window <= 0 or window > MAX_METRICS_WINDOW or window / interval > MAX_POINTS:
        raise APIError(
            422,
            "INVALID_METRICS_WINDOW",
            f"metrics_window_seconds must be 1-{MAX_METRICS_WINDOW} and at most "
            f"{MAX_POINTS} points",
        )
    return interval, window


def _alert_change_key(alert: MonitoringAlert) -> datetime:
    return max(
        _as_utc(value)
        for value in (alert.started_at, alert.resolved_at, alert.acknowledged_at)
        if value is not None
    )


class _MonitoringFeed:
    """Per-stream state: newest log row seen and the last change key sent per alert."""

    def __init__(
        self,
        request: Request,
        *,
        service_id: str | None,
        environment: str,
        limit: int,
        offset: int,
        metrics: tuple[int, int],
    ) -> None:
        self.request = request
        self.settings = request.app.state.settings
        self.service_id = service_id
        self.environment = environment
        self.limit = limit
        self.offset = offset
        self.metrics_interval, self.metrics_window = metrics
        self.last_seen: tuple[datetime, UUID] | None = None
        self.alert_keys: dict[UUID, datetime] = {}
        self.initialized_alerts = False
        self.snapshot_id = 0

    async def service_snapshot(self, db: AsyncSession, now: datetime) -> str:
        settings = self.settings
        threshold = settings.monitoring_error_rate_alert_threshold_percent
        service = await _service_item(
            db,
            environment=self.environment,
            now=now,
            health_rules_enabled=threshold is not None,
            health_minimum_samples=settings.monitoring_error_rate_alert_min_samples,
            health_threshold_percent=threshold,
        )
        current = self.environment == settings.app_env
        rows = [service][self.offset : self.offset + self.limit] if current else []
        return _sse_event(
            "service-snapshot",
            {
                "services": [item.model_dump(mode="json") for item in rows],
                "total": 1 if current else 0,
                "limit": self.limit,
                "offset": self.offset,
                "generated_at": now,
            },
        )

    async def metrics_snapshot(self, db: AsyncSession, now: datetime) -> list[str]:
        if not self.service_id:
            return []
        service_id = self.service_id
        end = now - timedelta(seconds=METRICS_STALE_ALLOWANCE)
        start = end - timedelta(seconds=self.metrics_window)
        cache: MetricsSnapshotCache = self.request.app.state.monitoring_metrics_cache
        snapshot = await cache.get(
            (service_id, self.environment, self.metrics_interval, self.metrics_window),
            lambda: build_service_metrics(
                db,
                service_id=service_id,
                environment=self.environment,
                start=start,
                end=end,
                interval_seconds=self.metrics_interval,
                now=now,
            ),
        )
        self.snapshot_id += 1
        return [
            _sse_event(
                "metrics-snapshot",
                snapshot,
                event_id=f"metrics-{snapshot.generated_at.timestamp():.6f}-{self.snapshot_id}",
            )
        ]

    def _log_query(self):
        query = select(MonitoringEvent).where(
            MonitoringEvent.environment == self.environment,
            MonitoringEvent.event_type.notin_(SAMPLE_EVENT_TYPES),
        )
        if self.service_id:
            query = query.where(MonitoringEvent.service == SERVICE_CODE)
        return query

    async def start_logs(self, db: AsyncSession) -> None:
        latest = await db.scalar(
            self._log_query()
            .order_by(MonitoringEvent.created_at.desc(), MonitoringEvent.id.desc())
            .limit(1)
        )
        if latest is not None:
            self.last_seen = (_as_utc(latest.created_at), latest.id)

    async def log_events(self, db: AsyncSession) -> list[str]:
        query = self._log_query()
        if self.last_seen is not None:
            last_at, last_id = self.last_seen
            query = query.where(
                or_(
                    MonitoringEvent.created_at > last_at,
                    and_(MonitoringEvent.created_at == last_at, MonitoringEvent.id > last_id),
                )
            )
        rows = list(
            await db.scalars(
                query.order_by(MonitoringEvent.created_at, MonitoringEvent.id).limit(
                    LOG_BACKLOG_LIMIT + 1
                )
            )
        )
        if len(rows) > LOG_BACKLOG_LIMIT:
            # A partial run of live rows would look complete; tell the client to refetch.
            await self.start_logs(db)
            return [
                _sse_event(
                    "refresh-required",
                    {
                        "scope": "events",
                        "service_id": self.service_id,
                        "reason": "STREAM_BACKLOG",
                        "message": "Too many log events arrived; reload the event list.",
                    },
                )
            ]
        if rows:
            self.last_seen = (_as_utc(rows[-1].created_at), rows[-1].id)
        return [
            _sse_event(
                "log-event",
                {"delivery": "live", "item": _event_out(row).model_dump(mode="json")},
            )
            for row in rows
        ]

    async def alert_updates(self, db: AsyncSession, now: datetime) -> list[str]:
        """Alerts whose state changed since the last emit; resolved ones are sent once.

        Resolutions are read over a fixed lookback, not from a watermark, so a resolve that
        commits after a newer change was sent is still seen; ``alert_keys`` dedupes.
        """
        scope = select(MonitoringAlert).where(MonitoringAlert.environment == self.environment)
        if self.service_id:
            scope = scope.where(MonitoringAlert.service_id == self.service_id)
        alerts = list(
            await db.scalars(
                scope.where(MonitoringAlert.status == "active")
                .order_by(MonitoringAlert.started_at.desc(), MonitoringAlert.id.desc())
                .limit(ALERT_SCAN_LIMIT)
            )
        )
        if not self.initialized_alerts:
            self.initialized_alerts = True
        else:
            alerts += await db.scalars(
                scope.where(
                    MonitoringAlert.status != "active",
                    MonitoringAlert.resolved_at >= now - ALERT_RESOLVED_LOOKBACK,
                )
                .order_by(MonitoringAlert.resolved_at.desc(), MonitoringAlert.id.desc())
                .limit(ALERT_SCAN_LIMIT)
            )
        messages = []
        for alert in sorted(alerts, key=_alert_change_key):
            key = _alert_change_key(alert)
            if self.alert_keys.get(alert.id) == key:
                continue
            self.alert_keys[alert.id] = key
            messages.append(
                _sse_event(
                    "alert-updated",
                    {"delivery": "live", "item": _alert_out(alert).model_dump(mode="json")},
                )
            )
        current = {alert.id for alert in alerts}
        self.alert_keys = {
            alert_id: key for alert_id, key in self.alert_keys.items() if alert_id in current
        }
        return messages

    async def initial(self, db: AsyncSession, now: datetime) -> list[str]:
        messages = [await self.service_snapshot(db, now)]
        messages += await self.metrics_snapshot(db, now)
        await self.start_logs(db)
        messages += await self.alert_updates(db, now)
        messages.append(
            _sse_event(
                "pipeline-status",
                await _pipeline_status(db, environment=self.environment, now=now),
            )
        )
        messages.append(
            _sse_event("stream-ready", {"metrics_service_id": self.service_id, "generated_at": now})
        )
        return messages

    async def changes(self, db: AsyncSession, now: datetime) -> list[str]:
        messages = await self.log_events(db)
        messages += await self.alert_updates(db, now)
        messages.append(await self.service_snapshot(db, now))
        messages += await self.metrics_snapshot(db, now)
        messages.append(
            _sse_event(
                "pipeline-status",
                await _pipeline_status(db, environment=self.environment, now=now),
            )
        )
        return messages


@router.get(
    "/stream",
    response_class=StreamingResponse,
    summary="Stream Platform Admin monitoring updates",
    description=(
        "Credentialed server-sent events. Initial order: service-snapshot, metrics-snapshot "
        "(only with service_id), alert-updated for active alerts, pipeline-status, then "
        "stream-ready. Committed changes then send log-event and alert-updated as "
        '`{delivery: "live", item}`, a fresh service-snapshot and, with service_id, a full '
        "metrics-snapshot (at most one change pass per second per stream; streams on one "
        "service share one metrics query per second). Older log rows are not replayed. "
        "More than 100 new log rows "
        "send refresh-required with scope `events` instead of partial rows. `limit`/`offset` "
        "page the service snapshot only. Session and role are revalidated on every pass and "
        "at least every 15 seconds without renewing idle expiry."
    ),
    responses={
        200: {
            "description": "SSE stream with initial snapshot and committed change events.",
            "content": {"text/event-stream": {"schema": {"type": "string"}}},
        },
        **ADMIN_AUTH_ERRORS,
        404: {"model": ErrorResponse, "description": "Service ID is unknown."},
        422: {
            "model": ErrorResponse,
            "description": (
                "INVALID_METRICS_INTERVAL, INVALID_METRICS_WINDOW, or service/environment "
                "filters do not match."
            ),
        },
        429: {
            "model": ErrorResponse,
            "description": "Per-process stream limit exceeded; see Retry-After.",
        },
        503: {
            "model": ErrorResponse,
            "description": "PostgreSQL notification stream is unavailable; see Retry-After.",
        },
    },
)
async def stream_monitoring(
    request: Request,
    service_id: str | None = Query(
        default=None,
        max_length=160,
        description=("Optional stable service ID for event/alert updates and metrics snapshots."),
    ),
    environment: str | None = Query(
        default=None, max_length=20, description="Environment name; defaults to APP_ENV."
    ),
    limit: int = Query(
        default=20,
        ge=1,
        le=100,
        description=("Maximum services in the initial and reconnect snapshot."),
    ),
    offset: int = Query(default=0, ge=0, description="Number of services skipped in the snapshot."),
    metrics_interval_seconds: int | None = Query(
        default=None, description="Metrics bucket size: 60 (default), 300, or 900 seconds."
    ),
    metrics_window_seconds: int | None = Query(
        default=None,
        description="Rolling metrics window; default 5400, at most 86400 and 500 points.",
    ),
) -> StreamingResponse:
    if request.headers.get("Origin") is not None:
        require_origin(request)
    metrics = _metrics_query(metrics_interval_seconds, metrics_window_seconds)
    settings = request.app.state.settings
    selected_environment = environment or settings.app_env
    if service_id:
        selected_environment = _resolve_service(service_id, environment)
    hub: MonitoringHub = request.app.state.monitoring_hub
    factory = request.app.state.session_factory
    async with factory() as db:
        principal = await get_principal(request, db)
        role = await db.get(UserPlatformRole, principal.user.id)
        if role is None:
            raise APIError(403, "ROLE_REQUIRED", "Platform Admin role is required")
        user_id = principal.user.id
        await db.commit()
    try:
        queue = await hub.reserve(user_id)
    except APIError:
        raise
    except Exception as exc:
        raise APIError(
            503,
            "MONITORING_STREAM_UNAVAILABLE",
            "Monitoring updates are temporarily unavailable",
            retry_after=5,
        ) from exc

    feed = _MonitoringFeed(
        request,
        service_id=service_id,
        environment=selected_environment,
        limit=limit,
        offset=offset,
        metrics=metrics,
    )

    async def events() -> AsyncIterator[str]:
        async with hub.subscribe(user_id, queue):
            yield "retry: 3000\n\n"
            first = True
            changed = False
            queried_at = 0.0
            while True:
                messages: list[str] = []
                terminal = False
                try:
                    async with factory() as db:
                        principal = await get_principal_without_touch(request, db)
                        if await db.get(UserPlatformRole, principal.user.id) is None:
                            messages = [_sse_event("access-ended", {"code": "ROLE_REQUIRED"})]
                            terminal = True
                        else:
                            now = datetime.now(UTC)
                            if first:
                                messages = await feed.initial(db, now)
                            elif changed:
                                messages = await feed.changes(db, now)
                            else:
                                messages = [
                                    _sse_event(
                                        "pipeline-status",
                                        await _pipeline_status(
                                            db, environment=selected_environment, now=now
                                        ),
                                    )
                                ]
                        await db.commit()
                except APIError as exc:
                    messages = [_sse_event("session-ended", {"code": exc.code})]
                    terminal = True
                queried_at = time.monotonic()
                first = False
                for message in messages:
                    yield message
                if terminal:
                    return
                try:
                    connected = await asyncio.wait_for(queue.get(), timeout=KEEPALIVE_SECONDS)
                except TimeoutError:
                    yield ": keep-alive\n\n"
                    changed = False
                    continue
                if not connected:
                    return
                changed = True
                # Coalesce bursts: at most one change pass per second per stream.
                pause = COALESCE_SECONDS - (time.monotonic() - queried_at)
                if pause > 0:
                    await asyncio.sleep(pause)

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        background=BackgroundTask(hub.release, user_id, queue),
        headers={
            "Cache-Control": "no-cache, no-transform",
            "X-Accel-Buffering": "no",
            "Connection": "keep-alive",
        },
    )


@router.post(
    "/alerts/{alert_id}/acknowledge",
    response_model=ApiResponse[MonitoringAlertOut],
    summary="Acknowledge an active monitoring alert",
    description=(
        "Idempotently records the first acknowledging Platform Admin and timestamp, writes the "
        "audit event in the same transaction, and leaves the alert active. Requires session, "
        "allowed Origin, and CSRF token."
    ),
    responses={
        **ADMIN_AUTH_ERRORS,
        404: {"model": ErrorResponse, "description": "Alert ID was not found."},
        409: {"model": ErrorResponse, "description": "Resolved alerts cannot be acknowledged."},
        422: {"model": ErrorResponse, "description": "Alert ID is not a valid UUID."},
        429: {
            "model": ErrorResponse,
            "description": "Request rate limit exceeded; see Retry-After.",
        },
    },
)
async def acknowledge_monitoring_alert(
    request: Request,
    alert_id: UUID = Path(description="Stable UUID of an active monitoring alert."),
    principal: Principal = Depends(require_active_csrf),
    _: Principal = Depends(require_platform_admin),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[MonitoringAlertOut]:
    alert = await db.scalar(
        select(MonitoringAlert).where(MonitoringAlert.id == alert_id).with_for_update()
    )
    if alert is None:
        raise APIError(404, "NOT_FOUND", "Monitoring alert was not found")
    if alert.status == "resolved":
        raise APIError(409, "ALERT_RESOLVED", "Resolved alerts cannot be acknowledged")
    if alert.acknowledged_at is None:
        alert.acknowledged_at = datetime.now(UTC)
        alert.acknowledged_by_user_id = principal.user.id
        record_audit(
            db,
            actor_user_id=principal.user.id,
            action="monitoring.alert.acknowledged",
            resource_type="monitoring_alert",
            resource_id=alert.id,
            request_id=getattr(request.state, "request_id", None),
            details={"service_id": alert.service_id, "code": alert.code},
        )
        monitoring_changed(db)
    await db.flush()
    return ok(_alert_out(alert))
