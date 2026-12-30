"""The locks of Postgres for the one SQLite connection every session of a test shares.

SQLite in memory has one transaction for all of them: a session that only read would undo, when it
closes, what another is writing, and two that write would mix. Here one that writes, or locks a row
(``FOR UPDATE``), makes the next one wait until it commits or rolls back."""

from __future__ import annotations

import asyncio
from typing import Any

from sqlalchemy import event
from sqlalchemy.ext.asyncio import AsyncEngine
from sqlalchemy.util import await_only

#: a session that waits longer waits for one that waits for it: Postgres locks rows, so two
#: sessions of one task may both write there. It then goes on beside it.
PATIENCE = 2.0


class _Turn:
    def __init__(self) -> None:
        self.writer: Any = None
        self.task: Any = None
        self.wrote: set[Any] = set()  # what has something of its own to commit or undo
        self.acting: Any = None
        self.waiting: list[asyncio.Future] = []

    async def take(self, connection: Any) -> None:
        here = asyncio.current_task()
        try:
            async with asyncio.timeout(PATIENCE):
                while self.writer not in (None, connection) and self.task is not here:
                    self.waiting.append(freed := asyncio.get_running_loop().create_future())
                    await freed
        except TimeoutError:
            pass
        self.writer, self.task = connection, here
        self.wrote.add(connection)

    def ended(self, connection: Any) -> None:
        self.wrote.discard(connection)
        if self.writer in (None, connection):
            self.writer = self.task = None
            waiting, self.waiting = self.waiting, []
            for freed in waiting:
                if not freed.done():
                    freed.set_result(None)


def _locks(statement: str, context: Any) -> bool:
    if statement.lstrip()[:6].upper() in ("INSERT", "UPDATE", "DELETE"):
        return True
    asked = getattr(getattr(context, "compiled", None), "statement", None)
    return getattr(asked, "_for_update_arg", None) is not None


def take_turns(engine: AsyncEngine) -> None:
    turn, dialect = _Turn(), engine.sync_engine.dialect

    @event.listens_for(engine.sync_engine, "before_cursor_execute")
    def write(connection, _cursor, statement, _parameters, context, _many) -> None:
        if turn.writer is not connection and _locks(statement, context):
            await_only(turn.take(connection))

    def acts(connection) -> None:
        turn.acting = connection

    event.listen(engine.sync_engine, "commit", acts)
    event.listen(engine.sync_engine, "rollback", acts)

    def only_its_own(end):
        def ends(dbapi_connection) -> None:
            connection, turn.acting = turn.acting, None
            if turn.wrote and connection not in turn.wrote:
                return  # it only read: what stands open is another's
            try:
                end(dbapi_connection)
            finally:
                turn.ended(connection)

        return ends

    dialect.do_commit = only_its_own(dialect.do_commit)
    dialect.do_rollback = only_its_own(dialect.do_rollback)
