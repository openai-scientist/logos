from datetime import UTC, datetime, timedelta
from typing import Any, Literal

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from management.core.clock import as_utc
from management.core.errors import APIError
from management.core.sse import sse_event
from management.monitoring.models import MonitoringAlert, MonitoringEvent, MonitoringWorkerState
from management.monitoring.queries import (
    SERVICE_METRICS_WINDOW_SECONDS,
    aggregate_requests,
    check_capture_coverage,
    event_to_public,
    fill_resource_points,
    monitoring_service_id,
    parse_service_id,
    request_bucket_points,
    request_events,
    resource_samples,
    unobserved_intervals,
)
from management.monitoring.schemas.admin_log_monitoring import (
    LogEventOut,
    MetricAvailability,
    MetricsPoint,
    MonitoringAlertOut,
    MonitoringServiceOut,
    ServiceMetrics,
    ServiceMetricsData,
)

RETENTION_MAX_DAYS = 14


WindowInput = tuple[datetime, datetime]


def _alert_out(alert: MonitoringAlert) -> MonitoringAlertOut:
    return MonitoringAlertOut(
        id=str(alert.id),
        service_id=alert.service_id,
        severity=alert.severity,
        code=alert.code,
        message=alert.message,
        started_at=as_utc(alert.started_at),
        resolved_at=as_utc(alert.resolved_at),
        acknowledged_at=as_utc(alert.acknowledged_at),
        acknowledged_by_user_id=(
            str(alert.acknowledged_by_user_id) if alert.acknowledged_by_user_id else None
        ),
        details=alert.details,
    )


def _event_out(event: MonitoringEvent) -> LogEventOut:
    public = event_to_public(event, environment=event.environment)
    return LogEventOut.model_validate(public)


def _resolve_service(service_id: str, environment: str | None = None) -> str:
    parsed = parse_service_id(service_id)
    if parsed is None:
        raise APIError(404, "NOT_FOUND", "Monitoring service was not found")
    _, service_environment = parsed
    if environment is not None and environment != service_environment:
        raise APIError(
            422, "SERVICE_ENVIRONMENT_MISMATCH", "Service and environment filters must match"
        )
    return service_environment


def _validate_window(
    from_time: datetime | None,
    to_time: datetime | None,
    *,
    now: datetime,
    default_seconds: int,
    max_days: int = RETENTION_MAX_DAYS,
    stale_allowance_seconds: int = 0,
) -> WindowInput:
    if (from_time is None) != (to_time is None):
        raise APIError(422, "INVALID_TIME_RANGE", "Provide both 'from' and 'to' timestamps")
    end = to_time or now - timedelta(seconds=stale_allowance_seconds)
    start = from_time or end - timedelta(seconds=default_seconds)
    if start.utcoffset() is None or end.utcoffset() is None:
        raise APIError(422, "TIMEZONE_REQUIRED", "Monitoring timestamps must include a timezone")
    start, end = start.astimezone(UTC), end.astimezone(UTC)
    if start >= end:
        raise APIError(422, "INVALID_TIME_RANGE", "The 'from' timestamp must be before 'to'")
    if end - start > timedelta(days=max_days):
        raise APIError(
            422, "TIME_RANGE_TOO_LARGE", f"Monitoring windows cannot exceed {max_days} days"
        )
    if end > now:
        raise APIError(422, "INVALID_TIME_RANGE", "The 'to' timestamp cannot be in the future")
    return start, end


_sse_event = sse_event


async def _pipeline_status(db: AsyncSession, *, environment: str, now: datetime) -> dict[str, Any]:
    states = list(
        (
            await db.scalars(
                select(MonitoringWorkerState).where(
                    MonitoringWorkerState.service == "platform-api",
                    MonitoringWorkerState.environment == environment,
                )
            )
        ).all()
    )
    active = [state for state in states if state.status in ("starting", "ready", "degraded")]
    if not active:
        telemetry_status = "unknown"
        observed_at = None
    elif any(as_utc(state.heartbeat_at) < now - timedelta(seconds=45) for state in active):
        telemetry_status = "unknown"
        observed_at = min(as_utc(state.heartbeat_at) for state in active)
    else:
        telemetry_status = (
            "degraded"
            if any(state.status != "ready" or state.dropped_count > 0 for state in active)
            else "healthy"
        )
        observed_at = min(as_utc(state.heartbeat_at) for state in active)
    return {
        "telemetry_connected": telemetry_status,
        "audit_pipeline_status": "unknown",
        "observed_at": observed_at,
        "worker_count": len(active),
    }


async def _service_item(
    db: AsyncSession,
    *,
    environment: str,
    now: datetime,
    health_rules_enabled: bool,
    health_minimum_samples: int | None,
    health_threshold_percent: float | None,
) -> MonitoringServiceOut:
    service_id = monitoring_service_id(environment)
    end = now - timedelta(seconds=45)
    start = end - timedelta(seconds=SERVICE_METRICS_WINDOW_SECONDS)
    coverage = await check_capture_coverage(
        db, environment=environment, start=start, end=end, now=now
    )
    events, exceeded = await request_events(db, environment=environment, start=start, end=end)
    available = coverage.available and not exceeded
    aggregate = aggregate_requests(events, SERVICE_METRICS_WINDOW_SECONDS)
    active_alerts = list(
        (
            await db.scalars(
                select(MonitoringAlert)
                .where(MonitoringAlert.service_id == service_id, MonitoringAlert.status == "active")
                .order_by(MonitoringAlert.started_at.desc(), MonitoringAlert.id.desc())
                .limit(5)
            )
        ).all()
    )
    recent_events = list(
        (
            await db.scalars(
                select(MonitoringEvent)
                .where(
                    MonitoringEvent.service == "platform-api",
                    MonitoringEvent.environment == environment,
                    MonitoringEvent.created_at >= start,
                    MonitoringEvent.created_at < now,
                )
                .order_by(MonitoringEvent.created_at.desc(), MonitoringEvent.id.desc())
                .limit(5)
            )
        ).all()
    )
    status: Literal["healthy", "warning", "critical", "unknown"] = "unknown"
    if (
        available
        and health_rules_enabled
        and health_minimum_samples is not None
        and health_threshold_percent is not None
        and aggregate.request_count >= health_minimum_samples
        and aggregate.error_rate_percent is not None
    ):
        status = (
            "warning" if aggregate.error_rate_percent >= health_threshold_percent else "healthy"
        )
        if active_alerts:
            status = (
                "critical"
                if any(alert.severity == "critical" for alert in active_alerts)
                else "warning"
            )
    metric_reason = "SAMPLE_LIMIT_EXCEEDED" if exceeded else coverage.reason_code
    return MonitoringServiceOut(
        id=service_id,
        code="platform-api",
        name="Platform API",
        category="api",
        environment=environment,
        status=status,
        observed_at=coverage.observed_at,
        stale_after_seconds=45,
        metrics_window_seconds=SERVICE_METRICS_WINDOW_SECONDS,
        latency_statistic="p95",
        metrics=ServiceMetrics(
            request_rate_per_second=aggregate.request_rate if available else None,
            error_rate_percent=aggregate.error_rate_percent if available else None,
            latency_ms=aggregate.p95_latency_ms if available else None,
            available=available,
            reason_code=metric_reason,
        ),
        alerts=[_alert_out(alert) for alert in active_alerts],
        recent_events=[_event_out(event) for event in recent_events],
    )


EVENT_METRICS = ("request_rate_per_second", "error_rate_percent", "latency_ms")
COLLECTOR_METRICS = ("cpu_percent", "memory_percent", "queue_depth")
EVENT_SOURCE = "monitoring_events"
RESOURCE_SOURCE = "resource.sampled"


def _metric_availability(
    points: list[dict[str, Any]],
    window_reason: str | None,
    sampled: dict[str, bool] | None = None,
) -> dict[str, MetricAvailability]:
    sampled = sampled or {}

    def state(reason: str | None, source: str | None) -> MetricAvailability:
        return MetricAvailability(available=reason is None, reason_code=reason, source=source)

    requests = sum(point["request_count"] for point in points)
    if window_reason is not None:
        reasons = dict.fromkeys(EVENT_METRICS, window_reason)
    else:
        latency_ready = any(point["latency_ms"] is not None for point in points)
        has_latency = any(point["latency_sample_count"] for point in points)
        reasons = {
            "request_rate_per_second": None,
            "error_rate_percent": None if requests else "NO_DATA",
            "latency_ms": (
                None if latency_ready else "INSUFFICIENT_SAMPLES" if has_latency else "NO_DATA"
            ),
        }
    result = {name: state(reasons[name], EVENT_SOURCE) for name in EVENT_METRICS}
    for name in COLLECTOR_METRICS:
        if not sampled.get(name):
            # No collector wrote a sample in this window.
            result[name] = state("SOURCE_NOT_CONFIGURED", None)
        elif window_reason is not None:
            result[name] = state(window_reason, RESOURCE_SOURCE)
        else:
            # Buckets without a sample stay null.
            result[name] = state(None, RESOURCE_SOURCE)
    return result


async def build_service_metrics(
    db: AsyncSession,
    *,
    service_id: str,
    environment: str,
    start: datetime,
    end: datetime,
    interval_seconds: int,
    now: datetime,
) -> ServiceMetricsData:
    """Request trend buckets for one service; unmeasured values stay null, never zero. A restart
    or another gap in the capture blanks the buckets it touches, not the whole window."""
    coverage = await check_capture_coverage(
        db, environment=environment, start=start, end=end, now=now
    )
    events, exceeded = await request_events(db, environment=environment, start=start, end=end)
    points = request_bucket_points(events, start=start, end=end, interval_seconds=interval_seconds)
    samples = await resource_samples(db, environment=environment, start=start, end=end)
    sampled = fill_resource_points(points, samples, start=start, interval_seconds=interval_seconds)
    gaps = (
        []
        if coverage.available
        else await unobserved_intervals(db, environment=environment, start=start, end=end)
    )
    step = timedelta(seconds=interval_seconds)
    observed = 0
    for point in points:
        since, until = point["timestamp"], min(point["timestamp"] + step, end)
        if exceeded or any(a < until and b > since for a, b in gaps):
            for name in (*EVENT_METRICS, *COLLECTOR_METRICS):
                point[name] = None
        else:
            observed += 1
    available = observed > 0
    reason_code = None
    if not available:
        reason_code = "SAMPLE_LIMIT_EXCEEDED" if exceeded else coverage.reason_code
    return ServiceMetricsData(
        service_id=service_id,
        environment=environment,
        generated_at=now,
        window={"from": start, "to": end},
        interval_seconds=interval_seconds,
        latency_statistic="p95",
        points=[MetricsPoint(**point) for point in points],
        available=available,
        reason_code=reason_code,
        metric_availability=_metric_availability(
            points, None if available else (reason_code or "CAPTURE_INCOMPLETE"), sampled
        ),
    )
