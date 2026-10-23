"""One PostgreSQL LISTEN connection per process, with a bounded wake-up queue per stream."""

import asyncio
from uuid import UUID

import asyncpg
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncEngine

from management.core.errors import APIError

MAX_STREAMS_PER_PROCESS = 64
MAX_STREAMS_PER_USER = 2


class ListenHub:
    """Queues carry wake-ups, never rows; a queue holds `True` (changed) or `False` (closed).

    Subclasses decide what a notification means by overriding `_notification`. Other dialects
    have no LISTEN: `start` does nothing and the subclass wakes queues locally.
    """

    def __init__(self, engine: AsyncEngine, channel: str) -> None:
        self._engine = engine
        self._channel = channel
        self._postgres = engine.dialect.name == "postgresql"
        self._subscribers: dict[UUID, set[asyncio.Queue[bool]]] = {}
        self._connection: AsyncConnection | None = None
        self._driver: asyncpg.Connection | None = None
        self._lock = asyncio.Lock()

    def _signal(self, user_id: UUID, *, connected: bool = True) -> None:
        for queue in self._subscribers.get(user_id, ()):
            if queue.full():
                if connected:
                    continue
                queue.get_nowait()
            queue.put_nowait(connected)

    def _signal_all(self, *, connected: bool = True) -> None:
        for user_id in self._subscribers:
            self._signal(user_id, connected=connected)

    def _notification(self, _connection, _pid: int, _channel: str, payload: str) -> None:
        raise NotImplementedError

    def _terminated(self, connection: asyncpg.Connection) -> None:
        if connection is self._driver:
            self._driver = None
            # Closing streams makes EventSource reconnect and obtain a fresh snapshot.
            self._signal_all(connected=False)

    async def start(self) -> None:
        if not self._postgres:
            return
        async with self._lock:
            if self._driver is not None and not self._driver.is_closed():
                return
            if self._connection is not None:
                await self._connection.invalidate()
                await self._connection.close()
                self._connection = None
            connection = await self._engine.connect()
            try:
                await connection.execution_options(isolation_level="AUTOCOMMIT")
                raw = await connection.get_raw_connection()
                driver = raw.driver_connection
                await driver.add_listener(self._channel, self._notification)
                driver.add_termination_listener(self._terminated)
            except BaseException:
                try:
                    await connection.invalidate()
                finally:
                    await connection.close()
                raise
            self._connection = connection
            self._driver = driver

    def _add(self, user_id: UUID) -> asyncio.Queue[bool]:
        queue: asyncio.Queue[bool] = asyncio.Queue(maxsize=1)
        self._subscribers.setdefault(user_id, set()).add(queue)
        return queue

    async def _reserve(self, user_id: UUID, code: str, message: str) -> asyncio.Queue[bool]:
        """Start listening, then add a queue unless the process or the user is at its limit."""
        await self.start()
        total = sum(len(items) for items in self._subscribers.values())
        if (
            total >= MAX_STREAMS_PER_PROCESS
            or len(self._subscribers.get(user_id, ())) >= MAX_STREAMS_PER_USER
        ):
            raise APIError(429, code, message, retry_after=15)
        return self._add(user_id)

    def release(self, user_id: UUID, queue: asyncio.Queue[bool]) -> None:
        queues = self._subscribers.get(user_id)
        if queues is None:
            return
        queues.discard(queue)
        if not queues:
            self._subscribers.pop(user_id, None)

    async def close(self) -> None:
        async with self._lock:
            self._signal_all(connected=False)
            driver, connection = self._driver, self._connection
            self._driver = None
            self._connection = None
            try:
                if driver is not None and not driver.is_closed():
                    driver.remove_termination_listener(self._terminated)
                    await driver.remove_listener(self._channel, self._notification)
            finally:
                if connection is not None:
                    await connection.close()
