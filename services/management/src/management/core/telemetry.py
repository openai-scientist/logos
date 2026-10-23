"""Allowlisted operational telemetry shared by every management process.

Events land in ``monitoring_events`` and show on the Platform Admin Log Monitoring page.
Callers name an event type from ``CATALOGUE``; the type fixes level, message and source,
and only its listed attribute keys survive. Nothing here may raise into business code.
"""

import logging
import math
import re
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from management.monitoring.models import MonitoringEvent

logger = logging.getLogger("management.telemetry")

MONITORING_CHANNEL = "platform_admin_monitoring"
MAX_ATTRIBUTE_TEXT = 80
_CONTROL = re.compile(r"[\x00-\x1f\x7f]")
# A token-like prefix at the start, or a URL anywhere.
_SECRET_VALUE = re.compile(r"(?:^(?:sk-|bearer |eyj))|(?:://)", re.IGNORECASE)


@dataclass(frozen=True)
class EventSpec:
    level: str
    message: str
    source: str
    attributes: frozenset[str] = frozenset()


def _spec(level: str, message: str, source: str, *attributes: str) -> EventSpec:
    return EventSpec(level, message, source, frozenset(attributes))


CATALOGUE: dict[str, EventSpec] = {
    "api.exception": _spec("error", "unhandled API error", "api", "error_class", "fingerprint"),
    "api.validation_failed": _spec(
        "warning", "request validation failed", "api", "error_count", "error_type"
    ),
    "auth.session_rejected": _spec("warning", "session rejected", "api", "error_code"),
    "auth.access_denied": _spec("warning", "access denied", "api", "error_code"),
    "auth.csrf_rejected": _spec("warning", "CSRF check failed", "api", "error_code"),
    "auth.origin_rejected": _spec("warning", "origin not allowed", "api", "error_code"),
    "engine.request.completed": _spec(
        "info", "engine request completed", "engine", "operation", "target"
    ),
    "engine.request.failed": _spec(
        "error", "engine request failed", "engine", "operation", "target", "error_code"
    ),
    "engine.contract_mismatch": _spec(
        "error", "engine contract mismatch", "engine", "operation", "target"
    ),
    "engine.callback_failed": _spec("error", "engine callback failed", "engine", "error_code"),
    "service.started": _spec("info", "service started", "engine", "version"),
    "service.ready": _spec("info", "service ready", "engine", "version"),
    "service.stopped": _spec("info", "service stopped", "engine", "version"),
    "integration.worker.started": _spec("info", "integration worker started", "worker"),
    "integration.worker.stopped": _spec("info", "integration worker stopped", "worker"),
    "integration.delivery.completed": _spec(
        "info", "integration delivery sent", "worker", "provider", "attempts"
    ),
    "integration.delivery.retry_scheduled": _spec(
        "warning",
        "integration delivery will retry",
        "worker",
        "provider",
        "attempts",
        "error_code",
        "retry_in_seconds",
    ),
    "integration.delivery.failed": _spec(
        "error", "integration delivery failed", "worker", "provider", "attempts", "error_code"
    ),
    "integration.queue.sampled": _spec(
        "info",
        "integration queue sampled",
        "worker",
        "pending",
        "sending",
        "failed",
        "oldest_pending_age_seconds",
    ),
    "resource.sampled": _spec(
        "info",
        "process resources sampled",
        "runtime",
        "cpu_percent",
        "memory_percent",
        "rss_bytes",
        "queue_depth",
    ),
    "research.run.started": _spec("info", "research run started", "api"),
    "research.run.completed": _spec("info", "research run completed", "api"),
    "research.run.failed": _spec("error", "research run failed", "api"),
    "provider.request.failed": _spec("warning", "provider request failed", "provider"),
}
# Periodic samples feed metrics, not the log feed.
SAMPLE_EVENT_TYPES = frozenset({"resource.sampled", "integration.queue.sampled"})
# Types an engine may send through the internal telemetry ingress.
ENGINE_EVENT_TYPES = frozenset(
    {
        "engine.request.completed",
        "engine.request.failed",
        "engine.contract_mismatch",
        "engine.callback_failed",
        "service.started",
        "service.ready",
        "service.stopped",
    }
)


def bounded_text(value: str | None, limit: int) -> str | None:
    if value is None:
        return None
    cleaned = " ".join(_CONTROL.sub(" ", str(value)).split())
    encoded = cleaned.encode("utf-8")
    if len(encoded) > limit:
        cleaned = encoded[:limit].decode("utf-8", errors="ignore")
    return cleaned


def _clean_value(value: object) -> object:
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return round(value, 3) if math.isfinite(value) else None
    if isinstance(value, str):
        if _SECRET_VALUE.search(value):
            return None
        return bounded_text(value, MAX_ATTRIBUTE_TEXT)
    return None


def sanitize_attributes(event_type: str, attributes: dict[str, Any] | None) -> dict[str, Any]:
    spec = CATALOGUE.get(event_type)
    if spec is None or not attributes:
        return {}
    cleaned = {key: _clean_value(attributes[key]) for key in spec.attributes if key in attributes}
    return {key: value for key, value in cleaned.items() if value is not None}


def build_event(
    event_type: str,
    *,
    service: str,
    environment: str,
    worker_id: str,
    request_id: str | None = None,
    trace_id: str | None = None,
    project_id: str | None = None,
    run_id: str | None = None,
    actor_id: str | None = None,
    provider_id: str | None = None,
    status_code: int | None = None,
    duration_ms: float | None = None,
    attributes: dict[str, Any] | None = None,
    created_at: datetime | None = None,
) -> dict[str, Any] | None:
    """A ``MonitoringEvent`` row as a dict, or None for an unknown event type."""
    spec = CATALOGUE.get(event_type)
    if spec is None:
        return None
    if duration_ms is not None and not math.isfinite(duration_ms):
        duration_ms = None
    return {
        "id": uuid4(),
        "event_type": event_type,
        "service": bounded_text(service, 64) or "unknown",
        "environment": bounded_text(environment, 20) or "unknown",
        "worker_id": bounded_text(worker_id, 36) or "unknown",
        "level": spec.level,
        "message": spec.message,
        "request_id": bounded_text(request_id, 64),
        "trace_id": bounded_text(trace_id, 64),
        "project_id": bounded_text(project_id, 64),
        "run_id": bounded_text(run_id, 64),
        "actor_id": bounded_text(actor_id, 64),
        "provider_id": bounded_text(provider_id, 100),
        "method": None,
        "route": None,
        "status_code": int(status_code) if status_code is not None else None,
        "duration_ms": max(0.0, round(float(duration_ms), 2)) if duration_ms is not None else None,
        "attributes": sanitize_attributes(event_type, attributes),
        "created_at": created_at or datetime.now(UTC),
    }


Sink = Callable[..., object]
_sink: Sink | None = None


def set_sink(sink: Sink | None) -> None:
    """Route ``emit`` in this process to a telemetry queue (the API's MonitoringTelemetry)."""
    global _sink
    _sink = sink


def emit(event_type: str, **fields: Any) -> None:
    """Best-effort: queue an event if this process has a sink; never raises."""
    sink = _sink
    if sink is None:
        return
    try:
        sink(event_type, **fields)
    except Exception as exc:  # telemetry must not break the caller
        logger.warning("telemetry emit failed (%s)", type(exc).__name__)


async def write_events(
    sessions: async_sessionmaker[AsyncSession], events: list[dict[str, Any]]
) -> bool:
    """Persist events from a process without a telemetry queue (the integration worker)."""
    if not events:
        return True
    try:
        async with sessions() as db, db.begin():
            db.add_all(MonitoringEvent(**event) for event in events)
            if db.get_bind().dialect.name == "postgresql":
                await db.execute(
                    text("SELECT pg_notify(:channel, 'changed')"),
                    {"channel": MONITORING_CHANNEL},
                )
        return True
    except Exception as exc:
        logger.warning("telemetry write failed (%s)", type(exc).__name__)
        return False
