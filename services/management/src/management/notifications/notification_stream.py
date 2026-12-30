"""Commit-aware invalidations for notification SSE streams."""

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from uuid import UUID

from sqlalchemy import event, text
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession
from sqlalchemy.orm import Session, SessionTransaction

from management.infra.listen_hub import ListenHub

CHANNEL = "platform_notifications"
RECIPIENTS_KEY = "notification_stream_recipients"
#: who is told, alone or with the project that changed
Recipient = UUID | tuple[UUID, UUID]


def notifications_changed(db: AsyncSession, user_id: UUID) -> None:
    """Invalidate this user's snapshot if the current transaction commits."""
    stream_changed(db.sync_session, RECIPIENTS_KEY, user_id)


def project_changed(db: AsyncSession, user_id: UUID, project_id: UUID) -> None:
    """Tell this user's open pages, if the current transaction commits, that the work of a project
    moved on. It leaves no notice: the pages only read the project again."""
    stream_changed(db.sync_session, RECIPIENTS_KEY, (user_id, project_id))


def stream_changed(session: Session, recipients_key: str, recipient_id: Recipient) -> None:
    """Record an invalidation in its owning transaction, including savepoints."""
    transaction = session.get_nested_transaction() or session.get_transaction() or session.begin()
    session.info.setdefault(recipients_key, {}).setdefault(transaction, set()).add(recipient_id)


class NotificationHub(ListenHub):
    """One PostgreSQL listener per API process, with bounded queues per connection.

    Signals carry only a recipient ID, and the project when its work changed. Streams read
    fresh, authorized snapshots, and the projects add up until a stream takes them;
    coalescing signals therefore loses no state. SQLite uses the same contract
    with local delivery after commit, for tests and local non-PostgreSQL use.
    """

    def __init__(
        self, engine: AsyncEngine, *, channel: str = CHANNEL, recipients_key: str = RECIPIENTS_KEY
    ) -> None:
        super().__init__(engine, channel)
        self._recipients_key = recipients_key
        self._projects: dict[asyncio.Queue[bool], set[UUID]] = {}

    def bind(self, db: AsyncSession) -> None:
        """Cover implicit request commits and explicit commits."""
        session = db.sync_session
        event.listen(session, "before_commit", self._before_commit)
        event.listen(session, "after_commit", self._after_commit)
        event.listen(session, "after_transaction_end", self._after_transaction_end)

    def _before_commit(self, session: Session) -> None:
        if session.in_nested_transaction() or not self._postgres:
            return
        # PostgreSQL delivers these only after commit; rollback cancels them.
        transaction = session.get_transaction()
        for recipient in session.info.get(self._recipients_key, {}).get(transaction, ()):
            parts = recipient if isinstance(recipient, tuple) else (recipient,)
            session.execute(
                text("SELECT pg_notify(:channel, :recipient)"),
                {"channel": self._channel, "recipient": ":".join(map(str, parts))},
            )

    def _after_commit(self, session: Session) -> None:
        transaction = session.get_nested_transaction() or session.get_transaction()
        pending = session.info.get(self._recipients_key, {})
        recipients = pending.pop(transaction, ())
        if transaction is not None and transaction.nested:
            # Releasing a savepoint only merges into its parent; the outer
            # transaction still decides whether anything becomes durable.
            pending.setdefault(transaction.parent, set()).update(recipients)
            return
        if not self._postgres:
            for recipient in recipients:
                self._deliver(recipient)

    def _after_transaction_end(self, session: Session, transaction: SessionTransaction) -> None:
        pending = session.info.get(self._recipients_key, {})
        pending.pop(transaction, None)
        if not pending:
            session.info.pop(self._recipients_key, None)

    def _notification(self, _connection, _pid: int, _channel: str, payload: str) -> None:
        try:
            user_id, *project = map(UUID, payload.split(":"))
        except ValueError:
            return
        self._deliver((user_id, project[0]) if project else user_id)

    def _deliver(self, recipient: Recipient) -> None:
        if isinstance(recipient, tuple):
            recipient, project_id = recipient
            for queue in self._subscribers.get(recipient, ()):
                self._projects.setdefault(queue, set()).add(project_id)
        self._signal(recipient)

    def take_projects(self, queue: asyncio.Queue[bool]) -> set[UUID]:
        """The projects whose work changed since this stream last asked."""
        return self._projects.pop(queue, set())

    @asynccontextmanager
    async def subscribe(self, user_id: UUID) -> AsyncIterator[asyncio.Queue[bool]]:
        # LISTEN must be active before the first snapshot to avoid a connect race.
        await self.start()
        queue = self._add(user_id)
        try:
            yield queue
        finally:
            self.release(user_id, queue)
            self._projects.pop(queue, None)
