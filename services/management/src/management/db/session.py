from collections.abc import AsyncIterator
from time import monotonic

from fastapi import Request
from sqlalchemy import event
from sqlalchemy.exc import DisconnectionError
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

#: A connection used less than this many seconds ago is taken without asking it first.
RESTED_SECONDS = 5.0


def ask_rested_connections(engine: AsyncEngine) -> None:
    """Ask a connection whether it is alive only when it has rested; ``pool_pre_ping`` asks before
    every use, two more round trips for each request. A connection the database closed, as at its
    restart, is known without asking."""
    sync = engine.sync_engine

    @event.listens_for(sync, "checkin")
    def _rests(_connection, record) -> None:
        record.info["rests_since"] = monotonic()

    @event.listens_for(sync, "checkout")
    def _is_taken(connection, record, _proxy) -> None:
        since = record.info.get("rests_since")
        if since is None:
            return  # just opened
        if connection.driver_connection.is_closed():
            raise DisconnectionError("the database closed this connection")
        if monotonic() - since < RESTED_SECONDS:
            return
        try:
            sync.dialect.do_ping(connection)
        except sync.dialect.loaded_dbapi.Error as error:
            raise DisconnectionError("the connection no longer answers") from error


async def get_db(request: Request) -> AsyncIterator[AsyncSession]:
    factory: async_sessionmaker[AsyncSession] = request.app.state.session_factory
    async with factory() as session:
        request.app.state.notification_hub.bind(session)
        request.app.state.invite_candidates_hub.bind(session)
        if hasattr(request.app.state, "monitoring_hub"):
            request.app.state.monitoring_hub.bind(session)
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise
