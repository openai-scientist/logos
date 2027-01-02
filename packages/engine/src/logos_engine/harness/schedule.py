"""A small scheduler of the work of a stage: units that run when what they read is written.

A ``Unit`` is one piece of work (a step of code, a call, a fan-out, a derived object, an agent
task, a question, a review) with the workspace objects it reads and writes, the units it must run
after, the slot it takes (``model``, ``table``, ``agent``, ``gate``) and whether a question waits
for it. ``Scheduler.run`` starts every unit that is ready at once:

- every unit of ``after`` has ended;
- no earlier unit that has not ended writes an object this unit reads or writes, or reads an
  object this unit writes: two units that write one object never overlap, and the declared order
  decides which goes first, so a journal of puts replays in the same order;
- its slot has room, and fewer than ``concurrency`` units run. A unit that ``asks`` waits for a
  person, not for the machine: it does not count toward ``concurrency`` and it takes the ``gate``
  slot, so one question is open at a time while the other units go on.

With ``concurrency`` 1 the units run one at a time in the order they are declared: the order of
the old prelude. Above 1, the units a question waits for go first (``feeds_question``, and every
unit such a unit reads from or runs after), then the declared order. ``deterministic`` makes the
order of starts a function of the declarations alone: the scheduler takes note of an ended unit
only once every unit declared before it that is running has ended too, so how long a unit runs
never changes which unit starts next (the mode of the tests).

Every unit emits one span (``timing.emit_span``) with the milliseconds it ran and the milliseconds
it waited for its slot after it was ready (``queued_ms``). A unit that asks emits none: the time a
question stands open is the researcher's, and the question has its own span.

Compared with open-source designs (read in their sources):

- LangGraph runs a node when a channel it reads has a new version (its Pregel loop) and steps in
  super-steps: every node of a step waits for the slowest. Here each unit starts as soon as it is
  ready, and the graph is the declared reads and writes, not a program of edges.
- Temporal separates the time an activity waits to be scheduled from the time it runs; the span
  of a unit carries both (``queued_ms`` and ``ms``). Its deterministic replay is kept by the
  journal of puts and the rule that two writers of one object never overlap, not by a server.
- Prefect keys a cache on the inputs of a task and its code; a derived object here is keyed the
  same way (``derive.Derive``), not a unit.
"""

from __future__ import annotations

import asyncio
import inspect
import time
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from .contract import current_unit
from .timing import KINDS, emit_span

#: The room of each slot: model calls share the process's call limiter, a table op holds frames
#: in memory, one agent task and one question run at a time.
SLOTS: Mapping[str, int] = {"model": 8, "table": 1, "agent": 1, "gate": 1}


@dataclass(frozen=True)
class Unit:
    """One piece of work of a stage. ``run(ctx, ws)`` does it; a function that is not a coroutine
    runs on a worker thread, as a tool does, so it may wait for a Platform call."""

    kind: str
    key: str
    run: Callable[[Any, Any], Any]
    reads: frozenset[str] = frozenset()
    writes: frozenset[str] = frozenset()
    after: tuple[str, ...] = ()
    slot: str | None = None
    #: A question waits for what this unit writes: it goes first when units run at once.
    feeds_question: bool = False
    #: The contract item the unit serves, for its span.
    item: str | None = None
    #: The unit puts a question to the researcher and waits for the answer (slot ``gate``).
    asks: bool = False

    def __post_init__(self) -> None:
        if self.kind not in KINDS:
            raise ValueError(f"unit {self.key!r}: kind {self.kind!r} is not one of {KINDS}")
        if self.slot is not None and self.slot not in SLOTS:
            raise ValueError(f"unit {self.key!r}: slot {self.slot!r} is not one of {list(SLOTS)}")
        if self.asks and self.slot != "gate":
            raise ValueError(f"unit {self.key!r}: a unit that asks takes the 'gate' slot")


def chain(steps: Sequence[Callable[[Any, Any], Any] | Unit], kind: str = "prelude") -> list[Unit]:
    """Units from a list that may hold plain functions: each function becomes a unit that runs
    after the one before it (the order of an old prelude); a unit stays as declared."""
    units: list[Unit] = []
    previous: str | None = None
    for index, step in enumerate(steps):
        if isinstance(step, Unit):
            units.append(step)
            previous = step.key
            continue
        name = getattr(step, "__name__", kind)
        key = name if all(u.key != name for u in units) else f"{name}#{index}"
        unit = Unit(kind, key, step, after=(previous,) if previous else ())
        units.append(unit)
        previous = unit.key
    return units


def _conflicts(earlier: Unit, later: Unit) -> bool:
    return bool(earlier.writes & (later.reads | later.writes) or earlier.reads & later.writes)


def feeders(units: Sequence[Unit]) -> set[str]:
    """The keys of the units a question waits for: those marked ``feeds_question``, and every
    unit such a unit runs after or reads what it writes, transitively."""
    found = {u.key for u in units if u.feeds_question}
    by_key = {u.key: u for u in units}
    grew = True
    while grew:
        grew = False
        for unit in units:
            if unit.key in found:
                continue
            for key in list(found):
                target = by_key[key]
                if unit.key in target.after or unit.writes & target.reads:
                    found.add(unit.key)
                    grew = True
                    break
    return found


@dataclass
class _Run:
    unit: Unit
    task: asyncio.Task[Any]


@dataclass
class Scheduler:
    """Runs units by their dependencies; see the module docstring."""

    ctx: Any
    ws: Any
    concurrency: int = 1
    deterministic: bool = False
    slots: Mapping[str, int] = field(default_factory=lambda: dict(SLOTS))
    clock: Callable[[], float] = time.monotonic
    #: Asked before each start; once it is true no unit starts and the run ends with those that
    #: are running (a stage limit).
    stop: Callable[[], bool] = lambda: False
    #: False: the units time themselves (each emits its own span), so the scheduler emits none.
    spans: bool = True
    #: The keys of units in the order they started, for tests and for the reader of a run.
    started: list[str] = field(default_factory=list)

    async def run(self, units: Sequence[Unit], done: Collection[str] = ()) -> list[str]:
        """Run ``units`` (those of ``done`` have already run); return the keys of the units that
        ran. The first error a unit raises propagates once every running unit has ended; no unit
        starts after it."""
        keys = [u.key for u in units]
        if len(set(keys)) != len(keys):
            raise ValueError("unit keys must be distinct")
        known = set(keys) | set(done)
        for unit in units:
            if missing := [k for k in unit.after if k not in known]:
                raise ValueError(f"unit {unit.key!r} runs after unknown units: {missing}")
        index = {u.key: i for i, u in enumerate(units)}
        first = feeders(units) if self.concurrency > 1 else set()
        waiting = [u for u in units if u.key not in done]
        ended: set[str] = set(done)
        ran: list[str] = []
        running: dict[str, _Run] = {}
        finished: dict[str, BaseException | None] = {}
        ready_since: dict[str, float] = {}
        failure: BaseException | None = None

        def blockers(unit: Unit) -> bool:
            if any(k not in ended for k in unit.after):
                return True
            return any(
                _conflicts(other, unit)
                for other in units[: index[unit.key]]
                if other.key not in ended
            )

        def has_room(unit: Unit) -> bool:
            # a unit that waits for the researcher holds no room of the machine
            working = sum(1 for r in running.values() if not r.unit.asks)
            if not unit.asks and working >= self.concurrency:
                return False
            if unit.slot is None:
                return True
            busy = sum(1 for r in running.values() if r.unit.slot == unit.slot)
            return busy < self.slots.get(unit.slot, 1)

        while waiting or running:
            if failure is None and not self.stop():
                now = self.clock()
                ready = [u for u in waiting if not blockers(u)]
                for unit in ready:
                    ready_since.setdefault(unit.key, now)
                ready.sort(key=lambda u: (u.key not in first, index[u.key]))
                if self.concurrency == 1:
                    ready = ready[:1] if not running else []
                for unit in ready:
                    if not has_room(unit):
                        continue
                    waiting.remove(unit)
                    self.started.append(unit.key)
                    running[unit.key] = _Run(
                        unit, asyncio.create_task(self._one(unit, ready_since[unit.key]))
                    )
            elif not running:
                break
            if not running:
                if waiting and failure is None and not self.stop():
                    stuck = ", ".join(u.key for u in waiting)
                    raise ValueError(f"units wait for each other and none can start: {stuck}")
                break
            tasks = {r.task: key for key, r in running.items()}
            done_now, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            for task in done_now:
                key = tasks[task]
                finished[key] = task.exception() if not task.cancelled() else None
            # in the deterministic mode an ended unit counts only once every running unit declared
            # before it has ended, so how long a unit takes never changes what starts next
            for key in sorted(finished, key=index.__getitem__):
                if self.deterministic and any(
                    index[k] < index[key] for k in running if k not in finished
                ):
                    continue
                error = finished.pop(key)
                running.pop(key)
                ended.add(key)
                ran.append(key)
                if error is not None and failure is None:
                    failure = error
        if failure is not None:
            raise failure
        return ran

    async def _one(self, unit: Unit, ready_at: float) -> Any:
        token = current_unit.set(unit.key)
        started = self.clock()
        result = "accepted"
        try:
            if inspect.iscoroutinefunction(unit.run):
                return await unit.run(self.ctx, self.ws)
            outcome = await asyncio.to_thread(unit.run, self.ctx, self.ws)
            return await outcome if inspect.isawaitable(outcome) else outcome
        except BaseException:
            result = "error"
            raise
        finally:
            current_unit.reset(token)
            if self.spans and not unit.asks:
                emit_span(
                    self.ctx,
                    unit.kind,
                    unit.key,
                    round((self.clock() - started) * 1000),
                    result=result,
                    item=unit.item,
                    queued_ms=round((started - ready_at) * 1000),
                )


__all__ = ["SLOTS", "Scheduler", "Unit", "chain", "feeders"]
