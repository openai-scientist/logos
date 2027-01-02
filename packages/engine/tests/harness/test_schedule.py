"""The scheduler of a stage's units: two writers of one object never overlap, and the first error
ends the run once the running units end."""

import asyncio
import time

import pytest

from logos_engine.harness.schedule import Scheduler, Unit

from .conftest import FakeCtx


class Recorder:
    """Units that sleep and record when they ran, by key."""

    def __init__(self) -> None:
        self.intervals: dict[str, tuple[float, float]] = {}

    def unit(self, key: str, seconds: float = 0.01, **declared) -> Unit:
        async def run(ctx, ws) -> None:
            start = time.monotonic()
            await asyncio.sleep(seconds)
            self.intervals[key] = (start, time.monotonic())

        return Unit("derive", key, run, **declared)

    def overlap(self, a: str, b: str) -> bool:
        (a0, a1), (b0, b1) = self.intervals[a], self.intervals[b]
        return a0 < b1 and b0 < a1


async def test_two_writers_of_one_object_never_overlap_and_run_in_declared_order():
    rec = Recorder()
    units = [
        rec.unit("first", 0.05, writes=frozenset({"recipe"})),
        rec.unit("second", 0.01, writes=frozenset({"recipe"})),
        rec.unit("reader", 0.01, reads=frozenset({"recipe"})),
    ]
    scheduler = Scheduler(FakeCtx(), None, 4)
    await scheduler.run(units)
    assert scheduler.started == ["first", "second", "reader"]
    assert not rec.overlap("first", "second") and not rec.overlap("second", "reader")


async def test_the_first_error_ends_the_run_once_running_units_end_and_starts_nothing_more():
    rec = Recorder()

    async def boom(ctx, ws):
        raise RuntimeError("broken")

    units = [Unit("prelude", "boom", boom), rec.unit("next", after=("boom",))]
    scheduler = Scheduler(FakeCtx(), None, 2)
    with pytest.raises(RuntimeError, match="broken"):
        await scheduler.run(units)
    assert scheduler.started == ["boom"]
