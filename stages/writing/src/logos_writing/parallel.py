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
from concurrent.futures import ThreadPoolExecutor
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


def side_by_side[T](ctx: Any, jobs: list[Callable[[], T]]) -> list[T]:
    """The results of ``jobs``, in their order, run at once (``in_order``)."""
    return list(in_order(ctx, jobs))
