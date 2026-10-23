"""LISTEN hub for the Platform Admin audit stream."""

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncEngine

from management.audit import notify
from management.infra.listen_hub import ListenHub


class AuditHub(ListenHub):
    def __init__(self, engine: AsyncEngine) -> None:
        super().__init__(engine, notify.CHANNEL)
        self.closed = False
        if not self._postgres:
            notify.register_local_hub(self)

    def wake(self) -> None:
        self._signal_all()

    def _notification(self, _connection, _pid: int, _channel: str, payload: str) -> None:
        if payload == "changed":
            self._signal_all()

    async def reserve(self, user_id: UUID) -> asyncio.Queue[bool]:
        return await self._reserve(user_id, "AUDIT_STREAM_LIMIT", "Too many audit streams are open")

    @asynccontextmanager
    async def subscribe(
        self, user_id: UUID, queue: asyncio.Queue[bool]
    ) -> AsyncIterator[asyncio.Queue[bool]]:
        try:
            yield queue
        finally:
            self.release(user_id, queue)

    async def close(self) -> None:
        self.closed = True
        notify.unregister_local_hub(self)
        await super().close()
