import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any

from management.connections.connectors.base import (
    Column,
    ConnectorError,
    QuerySource,
    RowStream,
    TableRef,
    TableSource,
)
from management.connections.google_drive_oauth import GoogleAccessRevoked, GoogleGrant
from management.identity.google_oauth import GoogleIdentity, GoogleOAuthError


class FakeEmailSender:
    """Keeps every message instead of sending it."""

    def __init__(self) -> None:
        self.sent: list[dict[str, str]] = []
        # Set to False to answer like a provider that refused the message.
        self.accept = True

    async def send(self, *, to: str, subject: str, text: str, html: str) -> bool:
        if self.accept:
            self.sent.append({"to": to, "subject": subject, "text": text, "html": html})
        return self.accept


class FakeGoogleOAuth:
    """Stands in for Google: every code is exchanged for the identity set here."""

    def __init__(self) -> None:
        # Who signs in next. Empty: the exchange fails, like a made-up code.
        self.identity: GoogleIdentity | None = None
        self.codes: list[str] = []
        # What is at every picture address. Empty: the picture cannot be had.
        self.image: bytes | None = None
        self.pictures: list[str] = []

    def authorization_url(self, state: str) -> str:
        return f"https://accounts.google.com/o/oauth2/v2/auth?state={state}"

    async def exchange(self, code: str) -> GoogleIdentity:
        self.codes.append(code)
        if self.identity is None:
            raise GoogleOAuthError
        return self.identity

    async def fetch_picture(self, url: str, max_bytes: int) -> bytes | None:
        self.pictures.append(url)
        return self.image


class FakeGoogleDriveOAuth:
    """Stands in for Google: every code is exchanged for the grant set here."""

    def __init__(self) -> None:
        # What the next exchange answers: a grant, or the error to raise. Empty: the
        # exchange fails, like a made-up code.
        self.grant: GoogleGrant | GoogleOAuthError | None = None
        self.codes: list[str] = []
        # Set to an event to keep every exchange waiting until the event is set.
        self.hold: asyncio.Event | None = None
        # Refresh tokens Google has taken back, and every one an access token was asked for.
        self.revoked: set[str] = set()
        self.refreshed: list[str] = []

    def authorization_url(self, state: str) -> str:
        return f"https://accounts.google.com/o/oauth2/v2/auth?state={state}"

    async def exchange(self, code: str) -> GoogleGrant:
        self.codes.append(code)
        if self.hold is not None:
            await self.hold.wait()
        if self.grant is None:
            raise GoogleOAuthError
        if isinstance(self.grant, GoogleOAuthError):
            raise self.grant
        return self.grant

    async def access_token(self, refresh_token: str) -> str:
        self.refreshed.append(refresh_token)
        if refresh_token in self.revoked:
            raise GoogleAccessRevoked
        return access_token_for(refresh_token)


def access_token_for(refresh_token: str) -> str:
    return f"access-for-{refresh_token}"


class FakeConnector:
    def __init__(self, factory: "FakeConnectorFactory") -> None:
        self._factory = factory

    async def _call(self) -> None:
        self._factory.tests_started += 1
        if self._factory.hold is not None:
            await self._factory.hold.wait()
        if self._factory.fail_with is not None:
            raise self._factory.fail_with

    async def test(self) -> None:
        await self._call()

    async def list_schemas(self) -> list[str]:
        await self._call()
        return sorted({schema for schema, _ in self._factory.tables})

    async def list_tables(self, schema: str, *, search: str | None, limit: int) -> list[TableRef]:
        await self._call()
        found = [
            TableRef(schema=schema, name=name, type="table", column_count=len(table.columns))
            for (table_schema, name), table in sorted(self._factory.tables.items())
            if table_schema == schema and (search or "").lower() in name.lower()
        ]
        return found[:limit]

    def _table(self, schema: str, name: str) -> "FakeTable":
        try:
            return self._factory.tables[schema, name]
        except KeyError:
            raise ConnectorError("source_not_found") from None

    async def list_columns(self, schema: str, table: str) -> list[Column]:
        await self._call()
        return self._table(schema, table).columns

    @asynccontextmanager
    async def open_rows(
        self, source: TableSource | QuerySource, *, max_rows: int | None
    ) -> AsyncIterator[RowStream]:
        await self._call()
        self._factory.sources.append(source)
        self._factory.row_limits.append(max_rows)
        if isinstance(source, QuerySource):
            table = self._factory.query_result
        else:
            table = self._table(source.schema_name, source.name)

        async def rows() -> AsyncIterator[tuple[Any, ...]]:
            for row in table.rows[:max_rows]:
                # An error among the rows is a failure part-way through the result.
                if isinstance(row, ConnectorError):
                    raise row
                # An event among the rows is a server that stops sending until it is set.
                if isinstance(row, asyncio.Event):
                    await row.wait()
                    continue
                self._factory.rows_read += 1
                yield row

        try:
            yield RowStream(columns=table.columns, rows=rows())
        finally:
            self._factory.streams_closed += 1


@dataclass
class FakeTable:
    columns: list[Column]
    rows: list[tuple[Any, ...] | ConnectorError | asyncio.Event] = field(default_factory=list)


class FakeConnectorFactory:
    """Stands in for external databases. It skips the network guard, so any host is accepted."""

    def __init__(self) -> None:
        self.built: list[dict[str, Any]] = []
        self.tests_started = 0
        # Set to make every connection attempt fail with it.
        self.fail_with: ConnectorError | None = None
        # Set to an event to keep every attempt waiting until the event is set.
        self.hold: asyncio.Event | None = None
        # The external database: tables by (schema, name), and what any query returns.
        self.tables: dict[tuple[str, str], FakeTable] = {}
        self.query_result = FakeTable(columns=[Column("n", "integer")], rows=[(1,)])
        self.sources: list[TableSource | QuerySource] = []
        self.row_limits: list[int | None] = []
        # Rows handed out so far, over every stream.
        self.rows_read = 0
        self.streams_closed = 0

    async def __call__(
        self, kind: str, config: dict[str, Any], secret: dict[str, Any]
    ) -> FakeConnector:
        self.built.append({"kind": kind, "config": config, "secret": secret})
        return FakeConnector(self)
