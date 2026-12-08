from collections import Counter
from datetime import UTC, datetime, timedelta

from fastapi import APIRouter, Depends, Request
from pydantic import BaseModel
from sqlalchemy import DateTime, func, select, type_coerce
from sqlalchemy.ext.asyncio import AsyncSession

from management.access.service import require_platform_admin
from management.core.responses import ApiResponse, ok
from management.core.sessions import Principal
from management.db.session import get_db
from management.monitoring.models import MonitoringEvent
from management.monitoring.queries import SERVICE_CODE

router = APIRouter(prefix="/admin/providers", tags=["provider monitoring"])


class RequestBucket(BaseModel):
    start: datetime
    requests: int


class ReliabilityBucket(RequestBucket):
    successful_requests: int


class RequestBreakdown(BaseModel):
    label: str
    requests: int


class ProviderMetrics(BaseModel):
    observed_from: datetime | None
    through: datetime
    requests_today: int | None
    average_latency_ms: float | None
    failure_rate: float | None
    reliability: list[ReliabilityBucket]
    recent_requests: list[RequestBucket]
    by_provider: list[RequestBreakdown]
    by_model: list[RequestBreakdown]
    by_capability: list[RequestBreakdown]


def _breakdown(counts: Counter[str]) -> list[RequestBreakdown]:
    return [RequestBreakdown(label=label, requests=count) for label, count in counts.most_common()]


def _utc(value: datetime) -> datetime:
    return value.replace(tzinfo=UTC) if value.tzinfo is None else value.astimezone(UTC)


@router.get(
    "/metrics",
    response_model=ApiResponse[ProviderMetrics],
    summary="Observed model provider traffic",
    description=(
        "Aggregates persisted upstream chat completion outcomes from the model gateway. "
        "Returns UTC day buckets for the last 14 calendar days and minute buckets for the last "
        "30 completed minutes. Totals and breakdowns cover the current UTC day through the last "
        "completed minute. Missing buckets are unobserved; they do not imply zero traffic. "
        "HTTP 2xx is success; upstream non-2xx, timeouts, and network failures are failures. "
        "Admin connection probes and cancelled requests are excluded."
    ),
)
async def get_provider_metrics(
    request: Request,
    _: Principal = Depends(require_platform_admin),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[ProviderMetrics]:
    through = datetime.now(UTC).replace(second=0, microsecond=0)
    today = through.replace(hour=0, minute=0)
    start = today - timedelta(days=13)
    recent_start = through - timedelta(minutes=30)
    scope = (
        MonitoringEvent.service == SERVICE_CODE,
        MonitoringEvent.environment == request.app.state.settings.app_env,
        MonitoringEvent.event_type.in_(("provider.request.completed", "provider.request.failed")),
        MonitoringEvent.status_code.is_not(None),
        MonitoringEvent.created_at < through,
    )
    requests = func.count()
    successful = requests.filter(MonitoringEvent.status_code.between(200, 299))
    day = func.date_trunc("day", MonitoringEvent.created_at, "UTC")
    minute = func.date_trunc("minute", MonitoringEvent.created_at, "UTC")
    if db.get_bind().dialect.name == "sqlite":
        day = func.strftime("%Y-%m-%d 00:00:00", MonitoringEvent.created_at)
        minute = func.strftime("%Y-%m-%d %H:%M:00", MonitoringEvent.created_at)
    day_bucket = type_coerce(day, DateTime(timezone=True))
    minute_bucket = type_coerce(minute, DateTime(timezone=True))
    days = (
        await db.execute(
            select(
                day_bucket,
                requests,
                successful,
                func.avg(MonitoringEvent.duration_ms),
                func.min(MonitoringEvent.created_at),
            )
            .where(*scope, MonitoringEvent.created_at >= start)
            .group_by(day)
            .order_by(day)
        )
    ).all()
    minutes = (
        await db.execute(
            select(minute_bucket, requests)
            .where(*scope, MonitoringEvent.created_at >= recent_start)
            .group_by(minute)
            .order_by(minute)
        )
    ).all()
    latest_day = days[-1] if days and _utc(days[-1][0]) == today else None
    by_provider: Counter[str] = Counter()
    by_model: Counter[str] = Counter()
    if latest_day is not None:
        model_id = MonitoringEvent.attributes["model"].as_string()
        breakdown = await db.execute(
            select(MonitoringEvent.provider_id, model_id, requests)
            .where(*scope, MonitoringEvent.created_at >= today)
            .group_by(MonitoringEvent.provider_id, model_id)
        )
        for provider, model, count in breakdown:
            by_provider[provider or "Unknown provider"] += count
            by_model[model or "Unknown model"] += count

    return ok(
        ProviderMetrics(
            observed_from=_utc(days[0][4]) if days else None,
            through=through,
            requests_today=latest_day[1] if latest_day is not None else None,
            average_latency_ms=latest_day[3] if latest_day is not None else None,
            failure_rate=1 - latest_day[2] / latest_day[1] if latest_day is not None else None,
            reliability=[
                ReliabilityBucket(start=_utc(bucket), requests=count, successful_requests=successes)
                for bucket, count, successes, _, _ in days
            ],
            recent_requests=[
                RequestBucket(start=_utc(bucket), requests=count) for bucket, count in minutes
            ],
            by_provider=_breakdown(by_provider),
            by_model=_breakdown(by_model),
            by_capability=(
                [RequestBreakdown(label="Chat completions", requests=latest_day[1])]
                if latest_day is not None
                else []
            ),
        )
    )
