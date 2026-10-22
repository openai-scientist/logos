"""Process-wide commit signal for new audit rows.

Registered once on the ``Session`` class, so every process that writes audit rows (API
workers and the integration worker) wakes admin audit streams without wiring a hub per
session. PostgreSQL gets a payload-less ``NOTIFY`` inside the committing transaction;
other dialects wake hubs living in this process after commit.
"""

import weakref
from typing import Protocol

from sqlalchemy import event, text
from sqlalchemy.orm import Session, SessionTransaction

from management.audit.models import AuditEvent

CHANNEL = "platform_admin_audit"
PENDING_KEY = "platform_admin_audit_pending"


class LocalHub(Protocol):
    def wake(self) -> None: ...


_local_hubs: weakref.WeakSet = weakref.WeakSet()


def register_local_hub(hub: LocalHub) -> None:
    _local_hubs.add(hub)


def unregister_local_hub(hub: LocalHub) -> None:
    _local_hubs.discard(hub)


def local_wakeup() -> None:
    for hub in list(_local_hubs):
        hub.wake()


def _pending(session: Session) -> set[SessionTransaction]:
    return session.info.setdefault(PENDING_KEY, set())


def _mark_if_audit(session: Session) -> None:
    if any(isinstance(item, AuditEvent) for item in session.new):
        transaction = session.get_nested_transaction() or session.get_transaction()
        if transaction is not None:
            _pending(session).add(transaction)


def _is_postgres(session: Session) -> bool:
    return session.get_bind().dialect.name == "postgresql"


def _before_flush(session: Session, _context, _instances) -> None:
    _mark_if_audit(session)


def _before_commit(session: Session) -> None:
    # Sessions run with autoflush off, so rows added since the last flush are only
    # flushed inside commit(); look at them here as well.
    _mark_if_audit(session)
    if session.in_nested_transaction() or not _is_postgres(session):
        return
    if session.get_transaction() in session.info.get(PENDING_KEY, ()):
        session.execute(
            text("SELECT pg_notify(:channel, :payload)"),
            {"channel": CHANNEL, "payload": "changed"},
        )


def _after_commit(session: Session) -> None:
    transaction = session.get_nested_transaction() or session.get_transaction()
    pending = session.info.get(PENDING_KEY)
    if transaction is None or not pending or transaction not in pending:
        return
    pending.discard(transaction)
    if transaction.nested:
        pending.add(transaction.parent)
    elif not _is_postgres(session):
        local_wakeup()


def _after_transaction_end(session: Session, transaction: SessionTransaction) -> None:
    pending = session.info.get(PENDING_KEY)
    if pending is None:
        return
    pending.discard(transaction)
    if not pending:
        session.info.pop(PENDING_KEY, None)


_LISTENERS = (
    ("before_flush", _before_flush),
    ("before_commit", _before_commit),
    ("after_commit", _after_commit),
    ("after_transaction_end", _after_transaction_end),
)

for _name, _listener in _LISTENERS:
    if not event.contains(Session, _name, _listener):
        event.listen(Session, _name, _listener)
