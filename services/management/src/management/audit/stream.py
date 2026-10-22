"""LISTEN hub for the Platform Admin audit stream; queues carry wakeups, never rows."""

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from uuid import UUID

import asyncpg
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncEngine

from management.audit import notify
from management.core.errors import APIError

MAX_STREAMS_PER_PROCESS = 64
MAX_STREAMS_PER_USER = 2


class AuditHub:
    def __init__(self, engine: AsyncEngine) -> None:
        self._engine = engine
        self._postgres = engine.dialect.name == "postgresql"
        self._subscribers: dict[UUID, set[asyncio.Queue[bool]]] = {}
        self._connection: AsyncConnection | None = None
        self._driver: asyncpg.Connection | None = None
        self._lock = asyncio.Lock()
        self.closed = False
        if not self._postgres:
            notify.register_local_hub(self)

    def wake(self) -> None:
        self._signal_all()

    def _signal_all(self, *, connected: bool = True) -> None:
        for queues in self._subscribers.values():
            for queue in queues:
                if queue.full():
                    if connected:
                        continue
                    queue.get_nowait()
                queue.put_nowait(connected)

    def _notification(self, _connection, _pid: int, _channel: str, payload: str) -> None:
        if payload == "changed":
            self._signal_all()

    def _terminated(self, connection: asyncpg.Connection) -> None:
        if connection is self._driver:
            self._driver = None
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
                await driver.add_listener(notify.CHANNEL, self._notification)
                driver.add_termination_listener(self._terminated)
            except BaseException:
                try:
                    await connection.invalidate()
                finally:
                    await connection.close()
                raise
            self._connection = connection
            self._driver = driver

    async def reserve(self, user_id: UUID) -> asyncio.Queue[bool]:
        await self.start()
        total = sum(len(items) for items in self._subscribers.values())
        if (
            total >= MAX_STREAMS_PER_PROCESS
            or len(self._subscribers.get(user_id, ())) >= MAX_STREAMS_PER_USER
        ):
            raise APIError(
                429, "AUDIT_STREAM_LIMIT", "Too many audit streams are open", retry_after=15
            )
        queue: asyncio.Queue[bool] = asyncio.Queue(maxsize=1)
        self._subscribers.setdefault(user_id, set()).add(queue)
        return queue

    @asynccontextmanager
    async def subscribe(
        self, user_id: UUID, queue: asyncio.Queue[bool]
    ) -> AsyncIterator[asyncio.Queue[bool]]:
        try:
            yield queue
        finally:
            self.release(user_id, queue)

    def release(self, user_id: UUID, queue: asyncio.Queue[bool]) -> None:
        queues = self._subscribers.get(user_id)
        if queues is None:
            return
        queues.discard(queue)
        if not queues:
            self._subscribers.pop(user_id, None)

    async def close(self) -> None:
        self.closed = True
        notify.unregister_local_hub(self)
        async with self._lock:
            self._signal_all(connected=False)
            driver, connection = self._driver, self._connection
            self._driver = None
            self._connection = None
            try:
                if driver is not None and not driver.is_closed():
                    driver.remove_termination_listener(self._terminated)
                    await driver.remove_listener(notify.CHANNEL, self._notification)
            finally:
                if connection is not None:
                    await connection.close()
