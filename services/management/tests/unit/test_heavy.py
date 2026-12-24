"""Work on tables takes turns by size: large ones, middle ones; small ones never wait."""

import asyncio
import threading
import time

import pytest

from management.core.heavy import LARGE, MIDDLE, run_heavy


class Meter:
    """How many pieces of work ran at the same moment, at most."""

    def __init__(self):
        self.lock, self.now, self.most = threading.Lock(), 0, 0

    def work(self, fails=False):
        with self.lock:
            self.now += 1
            self.most = max(self.most, self.now)
        time.sleep(0.03)
        with self.lock:
            self.now -= 1
        if fails:
            raise ValueError("this table is broken")
        return "done"


@pytest.mark.parametrize("size", [MIDDLE, LARGE])
async def test_tables_of_one_size_take_turns_and_a_broken_one_passes_its_turn_on(size):
    meter = Meter()
    done = await asyncio.gather(
        run_heavy(size, meter.work, True),
        *(run_heavy(size, meter.work) for _ in range(3)),
        return_exceptions=True,
    )
    assert meter.most == 1
    assert isinstance(done[0], ValueError) and done[1:] == ["done"] * 3


@pytest.mark.parametrize("size", [0, MIDDLE])
async def test_a_smaller_table_does_not_wait_for_a_large_one(size):
    held = threading.Event()
    large = asyncio.create_task(run_heavy(LARGE, held.wait, 10))
    await asyncio.sleep(0.05)
    try:
        assert await asyncio.wait_for(run_heavy(size, lambda: "done"), 2) == "done"
        assert not large.done()
    finally:
        held.set()
    assert await large


@pytest.mark.parametrize("size", [0, LARGE])
async def test_a_stopped_caller_leaves_the_turn_free(size):
    waiting = asyncio.create_task(run_heavy(size, time.sleep, 0.05))
    await asyncio.sleep(0.01)
    waiting.cancel()
    await asyncio.gather(waiting, return_exceptions=True)
    assert await asyncio.wait_for(run_heavy(LARGE, lambda: "done"), 2) == "done"
