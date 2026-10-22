"""Server-sent event framing shared by the admin streams."""

import json
from datetime import datetime
from typing import Any


def sse_event(name: str, payload: Any, *, event_id: str | None = None) -> str:
    prefix = f"event: {name}\n" + (f"id: {event_id}\n" if event_id else "")
    if name in {"session-ended", "access-ended"}:
        return f"{prefix}data: {json.dumps(payload, separators=(',', ':'))}\n\n"
    if hasattr(payload, "model_dump_json"):
        data = payload.model_dump_json()
    else:
        data = json.dumps(
            payload,
            separators=(",", ":"),
            default=lambda value: value.isoformat() if isinstance(value, datetime) else str(value),
        )
    return f"{prefix}data: {data}\n\n"
