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
#: Where an ask's live output goes as the model writes it: ("draft" | "code", data).
_live: ContextVar[Callable[[str, dict[str, Any]], None] | None] = ContextVar(
    "ask_live", default=None
)


def bind(
    sink: Callable[[dict[str, Any]], None],
    disarm: Callable[[], None],
    live: Callable[[str, dict[str, Any]], None] | None = None,
):
    return _sink.set(sink), _events.set([]), _disarm.set(disarm), _live.set(live)


def reset(tokens) -> None:
    _sink.reset(tokens[0])
    _events.reset(tokens[1])
    _disarm.reset(tokens[2])
    _live.reset(tokens[3])


def drafting() -> bool:
    """Whether this ask streams its output as the model writes it."""
    return _live.get() is not None


def draft(text: str) -> None:
    """Text of the answer as the model writes it, for the stream only: the answer that is saved
    is the one checked afterwards, which may drop sentences the excerpts do not support."""
    if text and (sink := _live.get()) is not None:
        sink("draft", {"text": text})


def code(text: str | None) -> None:
    """What the data analysis model writes as it writes it (its plan, then its code); None
    when it starts writing again, so what it wrote before is dropped."""
    if (sink := _live.get()) is not None and text != "":
        sink("code", {"reset": True} if text is None else {"text": text})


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
