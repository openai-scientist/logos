"""Ordered delivery of run events to the Platform callback.

One task per run reads events.jsonl after the cursor in delivery.json and posts batches in
order. At-least-once: the Platform dedupes on source_seq. Network errors are retried by the
client; when it gives up the task ends and the next event, or a restart, starts it again.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable

from logos_contract import EventEnvelope

from ..publish import PlatformClient, PlatformClosed, PlatformError
from ..store import RunStore

logger = logging.getLogger("logos_engine.outbox")
BATCH = 100
MAX_GAP_RESENDS = 5


class Outbox:
    def __init__(self, on_closed: Callable[[str], Awaitable[None]]):
        self._on_closed = on_closed
        self._tasks: dict[str, asyncio.Task[None]] = {}
        self._loop: asyncio.AbstractEventLoop | None = None
        self._closing = False
        self._forgotten: set[str] = set()

    async def forget(self, run_id: str) -> None:
        """Stop delivering a run for good: it is deleted and no event of it is read again."""
        self._forgotten.add(run_id)
        task = self._tasks.pop(run_id, None)
        if task is not None:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    def remember(self, store: RunStore, platform: PlatformClient) -> None:
        """Deliver a run again after a delete that did not remove it."""
        self._forgotten.discard(store.record.engine_run_id)
        self._ensure(store, platform)

    def attach(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop

    def notify(self, store: RunStore, platform: PlatformClient) -> None:
        """New events exist. Safe to call from any thread."""
        if self._loop is None or self._closing:
            return
        self._loop.call_soon_threadsafe(self._ensure, store, platform)

    def _ensure(self, store: RunStore, platform: PlatformClient) -> None:
        run_id = store.record.engine_run_id
        if run_id in self._forgotten:
            return
        task = self._tasks.get(run_id)
        if self._closing or (task is not None and not task.done()) or store.delivery()["closed"]:
            return
        self._tasks[run_id] = asyncio.get_running_loop().create_task(self._deliver(store, platform))

    async def wait_idle(self) -> None:
        while True:
            pending = [t for t in self._tasks.values() if not t.done()]
            if not pending:
                return
            await asyncio.gather(*pending, return_exceptions=True)

    async def close(self) -> None:
        self._closing = True
        for task in self._tasks.values():
            task.cancel()
        await asyncio.gather(*self._tasks.values(), return_exceptions=True)

    async def _deliver(self, store: RunStore, platform: PlatformClient) -> None:
        run_id = store.record.engine_run_id
        resends = 0
        try:
            while True:
                cursor = store.delivery()["delivered_seq"]
                batch: list[EventEnvelope] = store.events(cursor, BATCH)
                if not batch:
                    return
                gap = await platform.post_events(batch)
                if gap is None:
                    store.set_delivery(delivered_seq=batch[-1].source_seq)
                    resends = 0
                    continue
                resends += 1
                if gap == cursor or resends > MAX_GAP_RESENDS:
                    logger.error("run %s: Platform keeps reporting an event gap", run_id)
                    return
                store.set_delivery(delivered_seq=gap)  # resend from the next sequence
        except PlatformClosed:
            store.set_delivery(closed=True)
            await self._on_closed(run_id)
        except PlatformError as exc:
            logger.warning("run %s: event delivery stopped: %s", run_id, exc)
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001 - delivery never affects the run
            logger.exception("run %s: event delivery crashed", run_id)
