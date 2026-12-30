"""Work on tables takes turns by size: large ones, middle ones; small ones never wait."""

import asyncio
import threading
import time

import pytest

from management.core.heavy import LARGE, MIDDLE, run_heavy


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
