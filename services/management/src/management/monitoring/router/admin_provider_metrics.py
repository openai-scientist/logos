from collections import Counter
from datetime import UTC, datetime, timedelta

from fastapi import APIRouter, Depends, Request
from pydantic import BaseModel
from sqlalchemy import DateTime, func, select, type_coerce
from sqlalchemy.ext.asyncio import AsyncSession

from management.access.service import require_platform_admin
from management.core.clock import as_utc
from management.core.responses import ApiResponse, ok
from management.core.sessions import Principal
from management.db.session import get_db
from management.monitoring.agent_traffic import agent_calls, agent_model_ms, provider_hosts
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


class WindowTotals(BaseModel):
    """The whole 14-day window, so a quiet day still shows how the provider does."""

    requests: int
    failed: int
    average_latency_ms: float | None
    by_model: list[RequestBreakdown]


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
    window: WindowTotals


def _breakdown(counts: Counter[str]) -> list[RequestBreakdown]:
    return [RequestBreakdown(label=label, requests=count) for label, count in counts.most_common()]


@router.get(
    "/metrics",
    response_model=ApiResponse[ProviderMetrics],
    summary="Observed model provider traffic",
    description=(
        "Aggregates the model calls of the Workspace agents and the upstream chat completion "
        "outcomes of the model gateway. An agent's calls count when its turn reports them; a turn "
        "the provider refused after its retries counts as one failure. "
        "Returns UTC day buckets for the last 14 calendar days and minute buckets for the last "
        "30 completed minutes; `window` totals those 14 days. Other totals and breakdowns cover "
        "the current UTC day through the last "
        "completed minute. Missing buckets had no observed call. "
        "On the gateway HTTP 2xx is success; upstream non-2xx, timeouts, and network failures "
        "are failures. "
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
    answered: Counter[datetime] = Counter()
    asked: Counter[datetime] = Counter()
    per_minute: Counter[datetime] = Counter()
    first_seen: list[datetime] = []
    gateway_ms = gateway_window_ms = 0.0
    window_models: Counter[str] = Counter()
    for bucket, count, successes, average_ms, seen in days:
        asked[as_utc(bucket)] += count
        answered[as_utc(bucket)] += successes
        first_seen.append(as_utc(seen))
        gateway_window_ms += count * float(average_ms or 0)
        if as_utc(bucket) == today:
            gateway_ms = count * float(average_ms or 0)
    gateway_today, gateway_window = asked[today], asked.total()
    if gateway_window:
        model_name = MonitoringEvent.attributes["model"].as_string()
        for model, count in await db.execute(
            select(model_name, requests)
            .where(*scope, MonitoringEvent.created_at >= start)
            .group_by(model_name)
        ):
            window_models[model or "Unknown model"] += count
    for bucket, count in minutes:
        per_minute[as_utc(bucket)] += count
    by_provider: Counter[str] = Counter()
    by_model: Counter[str] = Counter()
    if gateway_today:
        model_id = MonitoringEvent.attributes["model"].as_string()
        breakdown = await db.execute(
            select(MonitoringEvent.provider_id, model_id, requests)
            .where(*scope, MonitoringEvent.created_at >= today)
            .group_by(MonitoringEvent.provider_id, model_id)
        )
        for provider, model, count in breakdown:
            by_provider[provider or "Unknown provider"] += count
            by_model[model or "Unknown model"] += count

    turns = await agent_calls(db, start=start, end=through)
    hosts = await provider_hosts(db)
    first_seen += [turns[0].at] if turns else []
    agents_answered_today = agents_today = 0
    for call in turns:
        day_start = call.at.replace(hour=0, minute=0, second=0, microsecond=0)
        count = call.answered + call.failed
        asked[day_start] += count
        answered[day_start] += call.answered
        window_models[call.model] += count
        if call.at >= recent_start:
            per_minute[call.at.replace(second=0, microsecond=0)] += count
        if day_start == today:
            agents_today += count
            agents_answered_today += call.answered
            by_provider[hosts.get(call.model, "Unknown provider")] += count
            by_model[call.model] += count
    environment = request.app.state.settings.app_env
    agents_ms = await agent_model_ms(db, environment=environment, start=today, end=through)
    agents_window_ms = await agent_model_ms(db, environment=environment, start=start, end=through)
    window_timed = gateway_window + sum(call.answered for call in turns)
    requests_today = asked[today]
    # What a refused turn waited says nothing of how long an answer takes, so it is left out.
    timed = gateway_today + agents_answered_today
    by_capability = Counter({"Agent turns": agents_today, "Chat completions": gateway_today})

    return ok(
        ProviderMetrics(
            observed_from=min(first_seen, default=None),
            through=through,
            requests_today=requests_today or None,
            average_latency_ms=(gateway_ms + agents_ms) / timed if timed else None,
            failure_rate=1 - answered[today] / requests_today if requests_today else None,
            reliability=[
                ReliabilityBucket(
                    start=bucket, requests=count, successful_requests=answered[bucket]
                )
                for bucket, count in sorted(asked.items())
                if count
            ],
            recent_requests=[
                RequestBucket(start=bucket, requests=count)
                for bucket, count in sorted(per_minute.items())
            ],
            by_provider=_breakdown(by_provider),
            by_model=_breakdown(by_model),
            by_capability=_breakdown(+by_capability),
            window=WindowTotals(
                requests=asked.total(),
                failed=asked.total() - answered.total(),
                average_latency_ms=(
                    (gateway_window_ms + agents_window_ms) / window_timed if window_timed else None
                ),
                by_model=_breakdown(window_models),
            ),
        )
    )
