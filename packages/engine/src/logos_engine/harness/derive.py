"""Derived objects: workspace objects code computes from other objects, again whenever those
change, and only then.

A stage declares each one once (``Derive``): the object it writes, the objects it reads and how
to compute it. Its input key is a digest of the version of every object it reads, the stage's
version and, when the stage gives one, its own ``key``: a key the object was already computed for
is not computed again, in this run or a rerun of the step (the keys live in the journal). A put to
an object outside ``reads`` never makes it due.

``Derivations`` runs them for one step. In the background mode (a stage that runs units at once) a
put to an object a derived object reads starts its computation at once, off the event loop, beside
whatever else runs; when its inputs change again while it computes, the old result is dropped, not
written, and it computes again. Without the background mode nothing runs until a reader asks.

A reader waits only for the derived objects it names (``HarnessTool.needs``,
``ContractItem.needs``): reading another object or asking the researcher never waits. A reader
waits at most ``Budgets.call_s`` for an object computed with a model (``slot="model"``) and as
long as it takes for one computed from the table; past that it goes on with the old version, and
``ready`` names that object as stale, so a check reads "not judged yet", never "met".

A version a computation puts into an object it also reads is its output: it does not make the
object due again.

Every computation emits one span of kind ``derive``: ``accepted`` when it wrote its value,
``cancelled`` when its inputs changed under it, ``error`` when it failed.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections import Counter
from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any

from ..agent import json_digest
from ..redact import scrub
from .contract import Actor, Workspace, current_unit
from .timing import emit_span

logger = logging.getLogger("logos_engine.harness")

STALE = "stale"


@dataclass(frozen=True)
class Derive:
    """One derived object: ``compute(ctx, ws)`` returns its new value (``None`` writes nothing)
    from the objects of ``reads``. ``key(ws)`` adds inputs that are not workspace objects (a
    setting) to its input key. ``slot`` is ``model`` when it calls a model, ``table`` when it reads
    the table. An ``optional`` one that fails keeps its old version and the run goes on; any other
    failure reaches the reader that waits for it."""

    name: str
    reads: tuple[str, ...]
    compute: Callable[[Any, Workspace], Any]
    key: Callable[[Workspace], str] | None = None
    slot: str = "table"
    optional: bool = False


_current: ContextVar[Derivations | None] = ContextVar("harness_derivations", default=None)


def current_derivations() -> Derivations | None:
    """The derived objects of the running step, or ``None`` outside one."""
    return _current.get()


@contextmanager
def bound_derivations(derivations: Derivations | None) -> Iterator[None]:
    token = _current.set(derivations)
    try:
        yield
    finally:
        _current.reset(token)


class Derivations:
    """The derived objects of one step; see the module docstring."""

    def __init__(
        self,
        ctx: Any,
        ws: Workspace,
        derives: Sequence[Derive],
        version: str,
        *,
        background: bool,
        known: dict[str, str],
        save: Callable[[], None] = lambda: None,
        model_wait_s: float | None = None,
    ) -> None:
        self._ctx = ctx
        self._ws = ws
        self._by_name = {d.name: d for d in derives}
        self._version = version
        self.background = background
        self._known = known
        self._save = save
        self._model_wait_s = model_wait_s
        self._tasks: dict[str, asyncio.Task[None]] = {}
        self._failed: dict[str, str] = {}  # name to the input key an optional one failed on
        self._loop: asyncio.AbstractEventLoop | None = None
        self._unwatch: Callable[[], None] | None = None
        #: How many times each object was computed, written or not.
        self.runs: Counter[str] = Counter()

    @property
    def loop(self) -> asyncio.AbstractEventLoop | None:
        """The event loop the step runs on; ``None`` before ``start``."""
        return self._loop

    @property
    def names(self) -> list[str]:
        return list(self._by_name)

    def input_key(self, name: str) -> str:
        d = self._by_name[name]
        own = f"derive:{d.name}"
        # a version the computation itself put is its output, not an input: it never makes it due
        versions = [
            (r, sum(1 for v in self._ws.history(r) if self._ws.unit_of(r, v) != own))
            for r in d.reads
        ]
        extra = d.key(self._ws) if d.key is not None else None
        return json_digest([self._version, d.name, versions, extra])

    def due(self, name: str) -> bool:
        key = self.input_key(name)
        return self._known.get(name) != key and self._failed.get(name) != key

    def failed(self) -> set[str]:
        """The optional objects whose computation failed for their current inputs."""
        return {n for n, key in self._failed.items() if key == self.input_key(n)}

    def running(self) -> set[str]:
        """The objects whose computation has started and not ended."""
        return {n for n, t in self._tasks.items() if not t.done()}

    def pending(self) -> set[str]:
        """The objects that are being computed or are due, in the background mode; none
        otherwise, since then a reader computes what it needs before it reads."""
        if not self.background:
            return set()
        running = {n for n, t in self._tasks.items() if not t.done()}
        return running | {n for n in self._by_name if self.due(n)}

    # -- lifetime -------------------------------------------------------------------------------

    def start(self) -> None:
        """Watch the workspace and, in the background mode, start every object that is due."""
        self._loop = asyncio.get_running_loop()
        self._unwatch = self._ws.watch(self._on_put)
        if self.background:
            for name in self._by_name:
                self._kick(name)

    async def close(self) -> None:
        """Stop watching and cancel what still runs (a stop of the step: what is due stays due)."""
        if self._unwatch is not None:
            self._unwatch()
            self._unwatch = None
        running = [t for t in self._tasks.values() if not t.done()]
        for task in running:
            task.cancel()
        await asyncio.gather(*running, return_exceptions=True)

    def _on_put(self, written: str) -> None:
        if not self.background or self._loop is None:
            return
        unit = current_unit.get()
        for d in self._by_name.values():
            if written in d.reads and unit != f"derive:{d.name}":
                self._loop.call_soon_threadsafe(self._kick, d.name)

    def _kick(self, name: str) -> None:
        task = self._tasks.get(name)
        if task is not None and not task.done():
            return  # it checks its inputs when it ends and computes again when they changed
        if task is not None and not task.cancelled():
            task.exception()  # a failure is raised to the reader of the next try, not lost
        if self.due(name):
            self._tasks[name] = asyncio.get_running_loop().create_task(self._compute(name))

    # -- computing ------------------------------------------------------------------------------

    async def _compute(self, name: str) -> None:
        d = self._by_name[name]
        while self.due(name):
            key = self.input_key(name)
            started = time.monotonic()
            self.runs[name] += 1
            token = current_unit.set(f"derive:{name}")
            try:  # the unit stays set through the put, so the version records it
                try:
                    value = await asyncio.to_thread(d.compute, self._ctx, self._ws)
                except Exception as exc:
                    self._span(name, started, "error")
                    if not d.optional:
                        raise
                    logger.warning("derived %s failed: %s", name, scrub(f"{exc!r}"))
                    self._failed[name] = key
                    return
                if self.input_key(name) != key:
                    self._span(name, started, "cancelled")  # its inputs changed: compute again
                    continue
                if value is not None:
                    self._ws.put(name, value, Actor.code)
            finally:
                current_unit.reset(token)
            self._known[name] = key
            self._save()
            self._span(name, started, "accepted")
            return

    def _span(self, name: str, started: float, result: str) -> None:
        emit_span(
            self._ctx, "derive", name, round((time.monotonic() - started) * 1000), result=result
        )

    def _wait_s(self, name: str) -> float | None:
        return self._model_wait_s if self._by_name[name].slot == "model" else None

    async def ready(self, names: Collection[str]) -> list[str]:
        """Wait until each named object is computed for its current inputs; return those a reader
        must take as stale (its wait ran out, or an optional one failed). An unknown name is
        not a derived object and is never waited for."""
        stale: list[str] = []
        for name in dict.fromkeys(n for n in names if n in self._by_name):
            if not self.background:
                if self.due(name):
                    await self._compute(name)
            else:
                self._kick(name)
                task = self._tasks.get(name)
                if task is not None and not task.done():
                    try:
                        await asyncio.wait_for(asyncio.shield(task), self._wait_s(name))
                    except TimeoutError:
                        stale.append(name)
                        continue
                elif task is not None and not task.cancelled() and task.exception() is not None:
                    raise task.exception()  # type: ignore[misc]
            if name in self._failed and self._failed[name] == self.input_key(name):
                stale.append(name)
        return stale

    async def first_ready(self, names: Collection[str]) -> None:
        """Wait until one of the named objects is computed, or until the wait of a model-computed
        one runs out; at once when one is computed already or none is being computed. The others
        may still run: whoever called judges again with what is done and comes back for the rest.
        The failure of an object that is not optional is raised, as ``ready`` raises it."""
        running = []
        for name in dict.fromkeys(n for n in names if n in self._by_name):
            if self.background:
                self._kick(name)
            task = self._tasks.get(name)
            if task is None or task.done():
                if task is not None and not task.cancelled() and task.exception() is not None:
                    raise task.exception()  # type: ignore[misc]
                return  # this one is computed (or, outside the background, computed by its reader)
            running.append((name, task))
        limits = [self._wait_s(name) for name, _ in running]
        timeout = None if None in limits else max(limits)  # type: ignore[type-var]
        done, _ = await asyncio.wait(
            [task for _, task in running], timeout=timeout, return_when=asyncio.FIRST_COMPLETED
        )
        for task in done:
            if not task.cancelled() and task.exception() is not None:
                raise task.exception()  # type: ignore[misc]

    async def settle_all(self) -> list[str]:
        """``ready`` for every derived object."""
        return await self.ready(self.names)


def check_derives(derives: Sequence[Derive], needs: Mapping[str, Collection[str]]) -> list[str]:
    """What is wrong with the derived objects of a stage: a name declared twice, an object that
    reads itself, and a reader (``needs``: reader to the names it needs) that needs an object no
    one derives."""
    names = [d.name for d in derives]
    problems = [
        f"derived object {n!r} is declared twice" for n in sorted(set(names)) if names.count(n) > 1
    ]
    problems += [f"derived object {d.name!r} reads itself" for d in derives if d.name in d.reads]
    for reader, wanted in needs.items():
        if unknown := sorted(set(wanted) - set(names)):
            problems.append(f"{reader} needs unknown derived objects: {', '.join(unknown)}")
    return problems
