"""The SDK's own tracing, kept in this process: no span leaves it.

``local_tracing`` turns the SDK's tracing on with ``LocalTraces`` as its only processor, which
replaces the SDK's exporter to OpenAI (``add_trace_processor`` would keep that exporter beside
it). Each span that ends is logged on the SDK's ``openai.agents`` logger and kept with its trace
until the runtime ``take``s it. A span summary holds its kind, name (tool, model or agent),
start, end, length and whether it failed: never a tool's input or output, and never an error's
message, which may quote data.
"""

from __future__ import annotations

import threading
from datetime import datetime
from typing import Any

from agents import set_trace_processors, set_tracing_disabled
from agents.logger import logger
from agents.tracing import Span, Trace, TracingProcessor


def _name(data: Any) -> str | None:
    if data.type == "generation":
        return data.model
    if data.type == "handoff":
        return data.to_agent
    name = getattr(data, "name", None)
    return name if isinstance(name, str) else None


def _milliseconds_between(start: str | None, end: str | None) -> float | None:
    if not start or not end:
        return None
    delta = datetime.fromisoformat(end) - datetime.fromisoformat(start)
    return round(delta.total_seconds() * 1000, 3)


def summary(span: Span[Any]) -> dict[str, Any]:
    data = span.span_data
    return {
        "type": data.type,
        "name": _name(data),
        "started_at": span.started_at,
        "ended_at": span.ended_at,
        "duration_ms": _milliseconds_between(span.started_at, span.ended_at),
        "error": span.error is not None,
    }


class LocalTraces(TracingProcessor):
    """Keeps the spans of the traces a runtime asked for, and logs every span."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._kept: dict[str, list[dict[str, Any]]] = {}

    def keep(self, trace_id: str) -> None:
        with self._lock:
            self._kept[trace_id] = []

    def take(self, trace_id: str) -> list[dict[str, Any]]:
        """The ended spans of a trace kept with ``keep``, in the order they ended."""
        with self._lock:
            return self._kept.pop(trace_id, [])

    def on_trace_start(self, trace: Trace) -> None:
        pass

    def on_trace_end(self, trace: Trace) -> None:
        pass

    def on_span_start(self, span: Span[Any]) -> None:
        pass

    def on_span_end(self, span: Span[Any]) -> None:
        try:
            item = summary(span)
        except Exception:  # a span this code does not know must not break the run
            return
        logger.info(
            "span %s name=%s duration_ms=%s error=%s trace=%s",
            item["type"],
            item["name"],
            item["duration_ms"],
            item["error"],
            span.trace_id,
        )
        with self._lock:
            kept = self._kept.get(span.trace_id)
            if kept is not None:
                kept.append(item)

    def shutdown(self) -> None:
        pass

    def force_flush(self) -> None:
        pass


TRACES = LocalTraces()


def local_tracing() -> LocalTraces:
    """Turn the SDK's tracing on with ``TRACES`` as its only processor (nothing is exported)."""
    set_trace_processors([TRACES])
    set_tracing_disabled(False)
    return TRACES
