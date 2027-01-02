"""Independent model calls of one step, run at once.

A step makes many calls that never read each other's answer: the plans of the sections, the ways
of writing one, the critics, the verifier's two passes and its batches. One after another they
take the sum of their times; at once, the longest. Each call is built with all it is given before
any runs, so it is given what it was given one by one, and the answers come back in the order of
the calls, so what the step does with them does not change. The engine caps the calls in flight
for the whole process (``max_concurrent_model_calls``) and shares one pause among them.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any


def in_order[T](ctx: Any, jobs: list[Callable[[], T]]) -> Iterator[T]:
    """The results of ``jobs``, run at once in up to ``parallel_calls`` threads (one by one with
    1), each given in their order as soon as it and the ones before it are done: a step shows
    each to the viewer while the later ones still run. The first that fails raises, as it would
    one by one."""
    settings = getattr(ctx, "settings", None)
    width = min(len(jobs), max(1, getattr(settings, "parallel_calls", 1)))
    if width <= 1:
        for job in jobs:
            yield job()
        return
    with ThreadPoolExecutor(max_workers=width) as pool:
        running = [pool.submit(job) for job in jobs]
        for r in running:
            yield r.result()


def even_parts[T](items: list[T], size: int, weight: Callable[[T], float]) -> list[list[T]]:
    """``items`` in as few parts as ``size`` to a part allows, each about as heavy as the others
    and in the items' own order. Parts read at once take as long as the heaviest: four sentences
    of twelve that make most of the claims were read in 44 seconds while the other two parts
    took eight (COIL run c8ae194c)."""
    count = -(-len(items) // size)
    parts: list[list[int]] = [[] for _ in range(count)]
    loads = [0.0] * count
    for n in sorted(range(len(items)), key=lambda n: (-weight(items[n]), n)):
        at = min(
            (k for k in range(count) if len(parts[k]) < size),
            key=lambda k: (loads[k], len(parts[k])),
        )
        parts[at].append(n)
        loads[at] += weight(items[n])
    return [[items[n] for n in sorted(part)] for part in parts]


class Ahead:
    """Work of a step begun before its turn, as soon as what it reads is settled, while the step
    goes on with the rest; ``take`` gives its result when the turn comes. Used in a ``with``, so
    no piece outlives the step: what was begun and is not wanted ends before the step does."""

    def __init__(self, ctx: Any):
        settings = getattr(ctx, "settings", None)
        self._width = max(1, getattr(settings, "parallel_calls", 1))
        self._pool: ThreadPoolExecutor | None = None
        self._begun: dict[Any, Future] = {}

    def __enter__(self) -> Ahead:
        if self._width > 1:
            self._pool = ThreadPoolExecutor(max_workers=self._width)
        return self

    def __exit__(self, *_: object) -> None:
        if self._pool is not None:
            self._pool.shutdown(wait=True, cancel_futures=True)

    def begin(self, key: Any, job: Callable[[], Any]) -> None:
        """Start ``job`` now, to be taken up under ``key``; nothing where the calls of a step run
        one by one."""
        if self._pool is not None:
            self._begun[key] = self._pool.submit(job)

    def take(self, key: Any, job: Callable[[], Any]) -> Any:
        """The result begun under ``key``, or of ``job``, run now, where none was."""
        begun = self._begun.pop(key, None)
        return begun.result() if begun is not None else job()

    def spare(self, key: Any) -> Any:
        """The result begun under ``key``, or None where none was begun or it failed: work a later
        step does itself when this one leaves it undone, so its fault is never this step's."""
        begun = self._begun.pop(key, None)
        if begun is None:
            return None
        try:
            return begun.result()
        except Exception:
            return None


class Firsts[T]:
    """What jobs run at once hand on before they end. Each job gives its first result as soon as
    it stands (``giving``) and works on; a job that reads them all waits for these (``all``), not
    for the ends. Put after the jobs it waits for, the one that waits never holds a thread they
    need: the pool starts jobs in their order (``in_order``)."""

    def __init__(self, keys: list[str]):
        self._got: dict[str, Future] = {k: Future() for k in keys}

    def giving[R](
        self, key: str, job: Callable[[Callable[[T], None]], R], ended: Callable[[R], T]
    ) -> Callable[[], R]:
        """``job`` as one that gives its first result by the function it is called with. One that
        ends without having given it gives what it ended with (``ended``); one that fails tells
        whoever waits."""
        got = self._got[key]

        def run() -> R:
            try:
                out = job(got.set_result)
            except BaseException as exc:
                if not got.done():
                    got.set_exception(exc)
                raise
            if not got.done():
                got.set_result(ended(out))
            return out

        return run

    def all(self) -> list[T]:
        """The first result of every job, in the order of the keys, once each has given it."""
        return [f.result() for f in self._got.values()]


def side_by_side[T](ctx: Any, jobs: list[Callable[[], T]]) -> list[T]:
    """The results of ``jobs``, in their order, run at once (``in_order``)."""
    return list(in_order(ctx, jobs))
