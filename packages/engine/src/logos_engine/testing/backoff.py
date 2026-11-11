"""The pause between two looks at a run state that has not arrived yet.

A wait that polls every 10 ms keeps the engine busy answering state requests for the whole run.
``Backoff`` starts at 10 ms and doubles up to 100 ms, so a short wait still returns fast and a long
one asks about ten times a second. Make one per wait; the caller keeps its own timeout.
"""

from __future__ import annotations

import asyncio

FIRST = 0.01
MOST = 0.1


class Backoff:
    def __init__(self) -> None:
        self._delay = FIRST

    async def __call__(self) -> None:
        await asyncio.sleep(self._delay)
        self._delay = min(self._delay * 2, MOST)
