"""Per-request progress for the optional single-turn event stream."""

from collections.abc import Callable
from contextvars import ContextVar
from datetime import UTC, datetime
from typing import Any

_sink: ContextVar[Callable[[dict[str, Any]], None] | None] = ContextVar(
    "ask_progress", default=None
)
_events: ContextVar[list[dict[str, Any]] | None] = ContextVar("ask_events", default=None)
_disarm: ContextVar[Callable[[], None] | None] = ContextVar("ask_disarm", default=None)
_draft: ContextVar[Callable[[str], None] | None] = ContextVar("ask_draft", default=None)


def bind(
    sink: Callable[[dict[str, Any]], None],
    disarm: Callable[[], None],
    draft: Callable[[str], None] | None = None,
):
    return _sink.set(sink), _events.set([]), _disarm.set(disarm), _draft.set(draft)


def reset(tokens) -> None:
    _sink.reset(tokens[0])
    _events.reset(tokens[1])
    _disarm.reset(tokens[2])
    _draft.reset(tokens[3])


def drafting() -> bool:
    """Whether this ask streams its answer as it is written."""
    return _draft.get() is not None


def draft(text: str) -> None:
    """Text of the answer as the model writes it, for the stream only: the answer that is saved
    is the one checked afterwards, which may drop sentences the excerpts do not support."""
    if text and (sink := _draft.get()) is not None:
        sink(text)


def emit(kind: str, label: str, sources: list[dict[str, str]] | None = None) -> None:
    sink, events = _sink.get(), _events.get()
    if sink is None or events is None:
        return
    event: dict[str, Any] = {"at": datetime.now(UTC).isoformat(), "type": kind, "label": label}
    if sources is not None:
        event["sources"] = sources
    events.append(event)
    sink(event)


def before_commit(step) -> None:
    events = _events.get()
    if events is not None:
        step.progress = list(events)
    if disarm := _disarm.get():
        disarm()
