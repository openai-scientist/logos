"""Process-wide, one-second cache of stream metrics snapshots.

Many monitoring streams can watch one service; they share one metrics query per second.
"""

import asyncio
import time
from collections.abc import Awaitable, Callable

from management.monitoring.schemas.admin_log_monitoring import ServiceMetricsData

CacheKey = tuple[str, str, int, int]
TTL_SECONDS = 1.0


class MetricsSnapshotCache:
    def __init__(self, ttl_seconds: float = TTL_SECONDS) -> None:
        self._ttl = ttl_seconds
        self._entries: dict[CacheKey, tuple[float, ServiceMetricsData]] = {}
        self._locks: dict[CacheKey, asyncio.Lock] = {}

    async def get(
        self, key: CacheKey, build: Callable[[], Awaitable[ServiceMetricsData]]
    ) -> ServiceMetricsData:
        lock = self._locks.setdefault(key, asyncio.Lock())
        async with lock:
            entry = self._entries.get(key)
            if entry is not None and time.monotonic() - entry[0] < self._ttl:
                return entry[1]
            try:
                snapshot = await build()
            except BaseException:
                self._locks.pop(key, None)
                raise
            now = time.monotonic()
            self._entries[key] = (now, snapshot)
            for stale in [k for k, (at, _) in self._entries.items() if now - at >= self._ttl]:
                self._entries.pop(stale, None)
                if not self._locks[stale].locked():
                    self._locks.pop(stale, None)
            return snapshot
