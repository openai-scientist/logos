"""Work on tables takes turns in this process, by the size of the table.

Reading or checking a table holds several times its size in memory for a while, and computes in
Python, which runs one thread at a time. Two large tables together may be more than the process
has, and a process out of memory is stopped with the work of everyone; several middle ones
together gain little and keep every other request waiting. So there is one
turn for tables of ``LARGE`` bytes or more and one for those of ``MIDDLE`` or more: a middle table
never waits for a large one, and a small one starts at once.
"""

from __future__ import annotations

import asyncio
import ctypes
import logging
import sys
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from typing import Any
from weakref import WeakKeyDictionary

logger = logging.getLogger("management.heavy")

#: The size of a table (its file, as stored) from which work on it takes a turn: the turn of the
#: large tables, and that of the middle ones.
LARGE = 4 * 1024 * 1024
MIDDLE = 256 * 1024

#: How long a computing thread keeps the interpreter while another waits, in seconds. A request
#: gives it up at each question to the database, and waited the default 5 ms each time to go on.
SWITCH = 0.0005

#: A table stored as parquet is about a third of its CSV: its bytes times this are its size.
PARQUET = 3

_turns: WeakKeyDictionary[asyncio.AbstractEventLoop, dict[int, asyncio.Lock]] = WeakKeyDictionary()


def answer_during_work() -> None:
    """Let requests go on while a thread computes (``SWITCH``)."""
    sys.setswitchinterval(SWITCH)


def _give_back() -> None:
    """Hand the memory a large table left free back to the system; glibc keeps it otherwise."""
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except (OSError, AttributeError):  # not glibc: nothing to do
        pass


@asynccontextmanager
async def heavy_turn(size: int) -> AsyncIterator[None]:
    """The turn of work on a table of ``size`` bytes, for work that also reads its file: a file
    read before its turn waits in memory. No turn inside a turn: it would wait for itself."""
    if size < MIDDLE:
        yield
        return
    lane = LARGE if size >= LARGE else MIDDLE
    turns = _turns.setdefault(asyncio.get_running_loop(), {})
    async with turns.setdefault(lane, asyncio.Lock()):
        try:
            yield
        finally:
            await asyncio.to_thread(_give_back)


async def run_heavy(size: int, work: Callable[..., Any], *args: Any) -> Any:
    """``work(*args)`` in a thread, in its turn (``heavy_turn``); its answer."""
    async with heavy_turn(size):
        return await asyncio.to_thread(work, *args)
