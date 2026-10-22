"""Telemetry ingress for engines: `POST /internal/engines/{engine_key}/telemetry`.

Each engine reports its own lifecycle and contract problems here with its service key.
Only `ENGINE_EVENT_TYPES` are accepted; level, message and source come from the
catalogue, attributes are filtered by the same allowlist as Platform events, and the
event time is the Platform's receive time.
"""

from typing import Any

from fastapi import APIRouter, Depends, Request
from pydantic import BaseModel, Field, field_validator

from management.core.engine_auth import require_engine_service
from management.core.telemetry import ENGINE_EVENT_TYPES

MAX_EVENTS = 50

router = APIRouter(
    prefix="/internal/engines",
    tags=["engine callbacks"],
    dependencies=[Depends(require_engine_service)],
)


class EngineTelemetryEvent(BaseModel):
    event_type: str
    request_id: str | None = Field(None, max_length=64)
    trace_id: str | None = Field(None, max_length=64)
    project_id: str | None = Field(None, max_length=64)
    run_id: str | None = Field(None, max_length=64)
    status_code: int | None = Field(None, ge=100, le=599)
    duration_ms: float | None = Field(None, ge=0)
    attributes: dict[str, Any] = Field(default_factory=dict, max_length=20)

    @field_validator("event_type")
    @classmethod
    def known_type(cls, value: str) -> str:
        if value not in ENGINE_EVENT_TYPES:
            raise ValueError(f"event_type must be one of {sorted(ENGINE_EVENT_TYPES)}")
        return value


class EngineTelemetryBatch(BaseModel):
    events: list[EngineTelemetryEvent] = Field(min_length=1, max_length=MAX_EVENTS)


class EngineTelemetryAccepted(BaseModel):
    accepted: int


@router.post(
    "/{engine_key}/telemetry",
    status_code=202,
    response_model=EngineTelemetryAccepted,
    summary="Report engine telemetry events",
    description=(
        "Queues up to 50 allowlisted engine events for Platform Admin log monitoring. "
        "Best effort: a full queue drops events and records a capture gap."
    ),
)
async def report_telemetry(
    engine_key: str, batch: EngineTelemetryBatch, request: Request
) -> EngineTelemetryAccepted:
    telemetry = request.app.state.monitoring_telemetry
    accepted = 0
    for event in batch.events:
        if telemetry.submit_event(
            event.event_type, service=engine_key, **event.model_dump(exclude={"event_type"})
        ):
            accepted += 1
    return EngineTelemetryAccepted(accepted=accepted)
