from sqlalchemy import create_engine, event
from sqlalchemy.orm import Session

from management.audit import notify
from management.audit.models import AuditEvent
from management.db.base import Base


class CountingHub:
    def __init__(self) -> None:
        self.wakes = 0

    def wake(self) -> None:
        self.wakes += 1


def _event() -> AuditEvent:
    return AuditEvent(actor_user_id=None, action="t", resource_type="t", resource_id="1")


def _session() -> Session:
    engine = create_engine("sqlite://")
    Base.metadata.create_all(engine, tables=[AuditEvent.__table__])
    return Session(engine, autoflush=False)


def _hub() -> CountingHub:
    hub = CountingHub()
    notify.register_local_hub(hub)
    return hub


def test_listeners_are_registered_once() -> None:
    assert event.contains(Session, "before_commit", notify._before_commit)


def test_commit_without_explicit_flush_wakes() -> None:
    hub = _hub()
    with _session() as session:
        session.add(_event())
        session.commit()
    assert hub.wakes == 1
    notify.unregister_local_hub(hub)


def test_commit_without_audit_rows_does_not_wake() -> None:
    hub = _hub()
    with _session() as session:
        session.commit()
    assert hub.wakes == 0
    notify.unregister_local_hub(hub)


def test_rollback_does_not_wake() -> None:
    hub = _hub()
    with _session() as session:
        session.add(_event())
        session.flush()
        session.rollback()
        session.commit()
    assert hub.wakes == 0
    notify.unregister_local_hub(hub)


def test_rolled_back_savepoint_does_not_wake() -> None:
    hub = _hub()
    with _session() as session:
        savepoint = session.begin_nested()
        session.add(_event())
        session.flush()
        savepoint.rollback()
        session.commit()
    assert hub.wakes == 0
    notify.unregister_local_hub(hub)


def test_released_savepoint_wakes_on_outer_commit() -> None:
    hub = _hub()
    with _session() as session:
        with session.begin_nested():
            session.add(_event())
        assert hub.wakes == 0
        session.commit()
    assert hub.wakes == 1
    notify.unregister_local_hub(hub)


def test_unregistered_hub_is_not_woken() -> None:
    first = _hub()
    notify.unregister_local_hub(first)
    second = _hub()
    with _session() as session:
        session.add(_event())
        session.commit()
    assert (first.wakes, second.wakes) == (0, 1)
    notify.unregister_local_hub(second)
