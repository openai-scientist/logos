"""Commit-aware invalidations for the Platform Admin monitoring stream."""

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from uuid import UUID

from sqlalchemy import event, text
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession
from sqlalchemy.orm import Session, SessionTransaction

from management.core.telemetry import MONITORING_CHANNEL
from management.infra.listen_hub import ListenHub

CHANNEL = MONITORING_CHANNEL
CHANGES_KEY = "platform_admin_monitoring_changes"
CHANGE_TOKEN = UUID(int=0)


def monitoring_changed(db: AsyncSession) -> None:
    """Publish one coalesced wakeup only after the owning transaction commits."""
    stream_changed(db.sync_session)


def stream_changed(session: Session) -> None:
    transaction = session.get_nested_transaction() or session.get_transaction() or session.begin()
    session.info.setdefault(CHANGES_KEY, {}).setdefault(transaction, set()).add(CHANGE_TOKEN)


class MonitoringHub(ListenHub):
    """Queues carry invalidations, never log data."""

    def __init__(self, engine: AsyncEngine) -> None:
        super().__init__(engine, CHANNEL)

    def bind(self, db: AsyncSession) -> None:
        session = db.sync_session
        event.listen(session, "before_commit", self._before_commit)
        event.listen(session, "after_commit", self._after_commit)
        event.listen(session, "after_transaction_end", self._after_transaction_end)

    def _before_commit(self, session: Session) -> None:
        if session.in_nested_transaction() or not self._postgres:
            return
        transaction = session.get_transaction()
        if CHANGE_TOKEN in session.info.get(CHANGES_KEY, {}).get(transaction, ()):
            session.execute(
                text("SELECT pg_notify(:channel, :payload)"),
                {"channel": CHANNEL, "payload": "changed"},
            )

    def _after_commit(self, session: Session) -> None:
        transaction = session.get_nested_transaction() or session.get_transaction()
        pending = session.info.get(CHANGES_KEY, {})
        tokens = pending.pop(transaction, ())
        if transaction is not None and transaction.nested:
            pending.setdefault(transaction.parent, set()).update(tokens)
        elif not self._postgres and tokens:
            self._signal_all()

    def _after_transaction_end(self, session: Session, transaction: SessionTransaction) -> None:
        pending = session.info.get(CHANGES_KEY, {})
        pending.pop(transaction, None)
        if not pending:
            session.info.pop(CHANGES_KEY, None)

    def _notification(self, _connection, _pid: int, _channel: str, payload: str) -> None:
        if payload == "changed":
            self._signal_all()

    @asynccontextmanager
    async def subscribe(
        self, user_id: UUID, queue: asyncio.Queue[bool]
    ) -> AsyncIterator[asyncio.Queue[bool]]:
        await self.start()
        try:
            yield queue
        finally:
            self.release(user_id, queue)

    async def reserve(self, user_id: UUID) -> asyncio.Queue[bool]:
        return await self._reserve(
            user_id, "MONITORING_STREAM_LIMIT", "Too many monitoring streams are open"
        )
