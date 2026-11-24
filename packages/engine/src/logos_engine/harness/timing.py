"""Where the time of a stage goes: the span event every timed piece of work emits, and the reader
that turns the events of a run into the numbers the stage is judged by.

``emit_span`` writes ``<engine_key>.span``: what ran (``kind``, ``name``, the ``item`` it served),
how long (``ms``), how long it waited for its slot first (``queued_ms``) and how it ended
(``result``). A span is emitted when the work ends, so its time stretches back from the event.

``summarize`` reads the events of a run (a list of the dicts ``events.jsonl`` holds) and returns a
``Timing``. It reads a run with no span too: every event that carries milliseconds (``ms``, or the
``model_ms`` and ``tools_ms`` of an agent turn) counts as work that ended at the event's time, so a
run saved before spans existed has a baseline.

- ``first_question_s``: seconds from the first event to the first gate that opens.
- ``waits``: for each answer, the seconds until the next gate opens (``until="question"``) or, after
  the last one, until the run ends (``until="end"``). A stage ends at its ``COMPLETED`` status:
  the wait for the researcher to accept it is not its time.
- ``active_s``: the wall time minus the time a gate stood open while no work ran. The researcher's
  thinking time is not the stage's time; work that runs while a gate is open stays in.
- ``blind_s``: seconds of ``active_s`` that no work interval covers, the time nothing explains.
- ``by_kind``: seconds and count of work per kind. A kind can overlap another (a tool runs inside
  the turn of an agent that waits for it), so the kinds do not add up to ``active_s``.
"""

import time
import uuid
from collections.abc import Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import Any

from ..agent import _emit_quietly

SPAN = "span"
GATE_OPENED = "run.gate_opened"
GATE_CLOSED = "run.gate_closed"

#: The kind of work a span names.
KINDS = ("derive", "by_code", "call", "fanout", "agent_task", "question", "review", "prelude")

#: The kind of work that an event with milliseconds from before spans stands for, by the end of its
#: type (``dataset.agent.tool`` -> ``agent.tool``). An event no entry names counts under its own
#: type.
LEGACY_KIND = {
    "agent.tool": "tool",
    "agent.turn": "model",
    "agent.call": "call",
    "settle": "derive",
}


@dataclass
class Timer:
    """The milliseconds a ``span`` block took, set when the block ends."""

    ms: int = 0
    result: str = "accepted"


@contextmanager
def span(
    ctx: Any,
    kind: str,
    name: str,
    *,
    item: str | None = None,
    parent: str | None = None,
    queued_ms: int = 0,
) -> Iterator[Timer]:
    """Time a block and emit its span when it ends. An exception ends the span with
    ``result="error"`` and goes on; set ``timer.result`` inside the block to say how it ended."""
    timer = Timer()
    started = time.monotonic()
    try:
        yield timer
    except BaseException:
        timer.result = "error"
        raise
    finally:
        timer.ms = round((time.monotonic() - started) * 1000)
        emit_span(
            ctx,
            kind,
            name,
            timer.ms,
            result=timer.result,
            item=item,
            parent=parent,
            queued_ms=queued_ms,
        )


def emit_span(
    ctx: Any,
    kind: str,
    name: str,
    ms: int,
    *,
    result: str = "accepted",
    item: str | None = None,
    parent: str | None = None,
    queued_ms: int = 0,
    span_id: str | None = None,
) -> str:
    """Emit ``<engine_key>.span`` for work that took ``ms`` and ended now; return its id. A context
    with no engine to speak for emits nothing."""
    ident = span_id or uuid.uuid4().hex[:12]
    payload: dict[str, Any] = {
        "id": ident,
        "parent": parent,
        "kind": kind,
        "name": name,
        "item": item,
        "ms": ms,
        "queued_ms": queued_ms,
        "result": result,
    }
    try:
        _emit_quietly(ctx, f"{ctx.engine_key}.{SPAN}", payload, f"{kind} {name}: {ms} ms")
    except AttributeError:
        pass
    return ident


Interval = tuple[float, float]


def _merge(spans: Iterable[Interval]) -> list[Interval]:
    merged: list[Interval] = []
    for start, end in sorted(s for s in spans if s[1] > s[0]):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def _length(spans: Iterable[Interval]) -> float:
    return sum(end - start for start, end in spans)


def _minus(whole: Sequence[Interval], taken: Sequence[Interval]) -> list[Interval]:
    """The parts of the merged intervals ``whole`` that the merged intervals ``taken`` leave."""
    left: list[Interval] = []
    for start, end in whole:
        cursor = start
        for t_start, t_end in taken:
            if t_end <= cursor or t_start >= end:
                continue
            if t_start > cursor:
                left.append((cursor, t_start))
            cursor = max(cursor, t_end)
        if cursor < end:
            left.append((cursor, end))
    return left


def _seconds(ts: Any) -> float:
    if isinstance(ts, (int, float)):
        return float(ts)
    if isinstance(ts, datetime):
        return ts.timestamp()
    return datetime.fromisoformat(str(ts).replace("Z", "+00:00")).timestamp()


@dataclass
class Wait:
    """The time from one answer to what came next."""

    gate_id: str
    wait_s: float
    until: str  # "question" or "end"


@dataclass
class Timing:
    wall_s: float = 0.0
    first_question_s: float | None = None
    waits: list[Wait] = field(default_factory=list)
    gate_idle_s: float = 0.0
    active_s: float = 0.0
    blind_s: float = 0.0
    spans: int = 0
    by_kind: dict[str, dict[str, float]] = field(default_factory=dict)

    @property
    def blind_share(self) -> float:
        return self.blind_s / self.active_s if self.active_s else 0.0

    @property
    def max_wait_s(self) -> float:
        return max((w.wait_s for w in self.waits), default=0.0)

    def as_dict(self) -> dict[str, Any]:
        return {**asdict(self), "blind_share": self.blind_share, "max_wait_s": self.max_wait_s}


def _work(event: Mapping[str, Any]) -> tuple[str, float] | None:
    """The kind and seconds of the work an event reports, or ``None`` when it reports none."""
    payload = event.get("payload") or {}
    kind_type = str(event.get("type") or "")
    if event.get("class") == "platform" or kind_type.startswith("run."):
        return None
    if kind_type.endswith(f".{SPAN}"):
        ms = payload.get("ms")
        return (
            (str(payload.get("kind") or SPAN), ms / 1000) if isinstance(ms, (int, float)) else None
        )
    ending = kind_type.split(".", 1)[1] if "." in kind_type else kind_type
    if ending == "agent.turn":
        model = payload.get("model_ms")
        tools = payload.get("tools_ms")
        if not isinstance(model, (int, float)) or not isinstance(tools, (int, float)):
            return None
        return LEGACY_KIND[ending], (model + tools) / 1000  # the turn, tools included
    if ending == "progress":  # a finished background task says how many seconds it took
        seconds = payload.get("seconds")
        if payload.get("state") == "done" and isinstance(seconds, (int, float)):
            return "progress", float(seconds)
        return None
    ms = payload.get("ms")
    if isinstance(ms, bool) or not isinstance(ms, (int, float)):
        return None
    return LEGACY_KIND.get(ending, ending), ms / 1000


STAGE_STATUS = "stage.status_changed"
COMPLETED = "COMPLETED"


def _status(event: Mapping[str, Any]) -> str:
    return str((event.get("payload") or {}).get("status") or "")


def summarize(events: Iterable[Mapping[str, Any]], stage: str | None = None) -> Timing:
    """The timing of one stage run from its events, in any order. The events of a run that spans
    several stages are read for one of them with ``stage`` (the ``stage_key`` of its events); the
    stage starts at its own first event."""
    rows = [
        (e, _seconds(e["ts"]))
        for e in events
        if e.get("ts") is not None and (stage is None or e.get("stage_key") == stage)
    ]
    if not rows:
        return Timing()
    rows.sort(key=lambda r: r[1])
    # the stage ends when it completes: the wait for the researcher to accept it is not its time
    done = [at for e, at in rows if e.get("type") == STAGE_STATUS and _status(e) == COMPLETED]
    if done:
        rows = [r for r in rows if r[1] <= done[0]]
    start, end = rows[0][1], rows[-1][1]
    timing = Timing(wall_s=end - start)

    opened: dict[str, float] = {}
    gates: list[Interval] = []
    answers: list[tuple[str, float]] = []
    questions: list[float] = []
    work: list[Interval] = []
    for event, at in rows:
        kind_type = str(event.get("type") or "")
        gate_id = str((event.get("payload") or {}).get("gate_id") or "")
        if kind_type == GATE_OPENED:
            questions.append(at)
            opened[gate_id] = at
        elif kind_type == GATE_CLOSED:
            answers.append((gate_id, at))
            if gate_id in opened:
                gates.append((opened.pop(gate_id), at))
            continue
        found = _work(event)
        if found is None:
            continue
        kind, seconds = found
        work.append((max(start, at - seconds), at))
        slot = timing.by_kind.setdefault(kind, {"s": 0.0, "count": 0})
        slot["s"] = round(slot["s"] + seconds, 3)
        slot["count"] += 1
        if kind_type.endswith(f".{SPAN}"):
            timing.spans += 1
    gates.extend((since, end) for since in opened.values())  # a gate still open at the end

    if questions:
        timing.first_question_s = questions[0] - start
    for gate_id, answered in answers:
        later = [q for q in questions if q > answered]
        timing.waits.append(
            Wait(
                gate_id,
                (later[0] if later else end) - answered,
                "question" if later else "end",
            )
        )

    busy = _merge(work)
    idle = _minus(_merge(gates), busy)
    timing.gate_idle_s = _length(idle)
    timing.active_s = timing.wall_s - timing.gate_idle_s
    uncovered = _minus(_minus([(start, end)], _merge(idle)), busy)
    timing.blind_s = _length(uncovered)
    return timing
