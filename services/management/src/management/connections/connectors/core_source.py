"""Every Platform connection, seen through the connector core's three verbs.

The Platform's routes are written against a wider interface: the frontend asks for schemas, then
tables, then columns, as three separate calls, and that is what its screens need. The core asks
one question instead — describe what is there — and the two are not in conflict: one adapter
composes the three calls into a card, so each connector keeps the methods its routes use and the
whole set satisfies the core at the same time.

One adapter rather than eleven edits. The mapping is the same for every kind, so writing it once
is also the only way to be sure every kind answers the three verbs alike.
"""

from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from logos_connectors import manifest
from logos_connectors.base import Snapshot, chunks_to
from logos_contract.connectors import DescribeCard, DescribeColumn, DescribeTable

from management.connections.connectors.base import AnySource, Connector
from management.connections.connectors.csv_export import export_csv

if TYPE_CHECKING:  # pragma: no cover - typing only
    from collections.abc import AsyncIterator

#: How many tables of one schema a card lists. A card is read by a person or a model, and a
#: database with thousands of tables would make one unreadable either way.
TABLE_LIMIT = 200
#: How large a fetched snapshot may be, unless the caller says otherwise.
MAX_SNAPSHOT_BYTES = 1 << 30


@dataclass(frozen=True)
class SchemaRef:
    """What to describe: one schema of the connection, or all of them when the name is None."""

    schema: str | None = None


class PlatformSource:
    """A saved Platform connection answering ``check``, ``describe`` and ``fetch``.

    ``kind`` is the registry entry of the connection's kind, so a caller can ask where this source
    may run and whether it needed a credential without knowing which class implements it.
    """

    def __init__(self, connector: Connector, kind_key: str) -> None:
        from logos_connectors.registry import lookup

        self._connector = connector
        self.kind = lookup(kind_key)

    async def check(self) -> None:
        """Connect and run a trivial statement. The Platform's own name for this is ``test``."""
        await self._connector.test()

    async def describe(self, ref: SchemaRef | None = None) -> DescribeCard:
        """One card built from the three listing calls the routes make separately.

        Column lists are read from metadata only, which is what keeps a card free of cell values:
        there is no path here that reads a row.
        """
        schemas = [ref.schema] if ref and ref.schema else await self._connector.list_schemas()
        tables: list[DescribeTable] = []
        for schema in schemas:
            for table in await self._connector.list_tables(schema, search=None, limit=TABLE_LIMIT):
                columns = await self._connector.list_columns(table.schema, table.name)
                tables.append(
                    DescribeTable(
                        name=table.name,
                        schema_name=table.schema,
                        columns=[
                            DescribeColumn(name=column.name, type=column.type) for column in columns
                        ],
                    )
                )
        return DescribeCard(
            source_kind=self.kind.key,
            tables=tables,
            # A database carries no licence document: the researcher configured it with their own
            # credentials and is the one who may read it. The question the Platform asks of such a
            # connection is where its data may be stored, not what its terms allow.
            licence=None,
            as_of=datetime.now(UTC),
        )

    @asynccontextmanager
    async def fetch(
        self,
        ref: AnySource,
        destination: Path,
        *,
        max_bytes: int = MAX_SNAPSHOT_BYTES,
    ) -> "AsyncIterator[Snapshot]":
        """Read the source once and store it as a CSV snapshot with its provenance.

        A query is recorded in the manifest by digest only: its text holds the values it filters
        on. Leaving the block closes the connection, however far the read got.
        """
        async with self._connector.open_rows(ref, max_rows=None) as stream:
            exported = await export_csv(stream, max_bytes=max_bytes)
            with exported:

                async def chunks() -> "AsyncIterator[bytes]":
                    while block := exported.read(1 << 16):
                        yield block

                stored = await chunks_to(destination, chunks(), max_bytes=max_bytes)

        yield Snapshot(
            path=destination,
            size_bytes=stored.digests.size_bytes,
            sha256=stored.digests.sha256,
            manifest=manifest.build(
                filename=destination.name,
                path=destination,
                format="csv",
                size_bytes=stored.digests.size_bytes,
                sha256=stored.digests.sha256,
                source_kind=self.kind.key,
                # Nothing was published to compare against: this snapshot is the answer to a
                # query, which did not exist before it was asked.
                checksum_state=stored.checksum_state,
                title=_source_title(ref),
                query=_query_of(ref),
            ),
        )


def _source_title(source: AnySource) -> str:
    """A name for what was read, holding no query text."""
    kind: Any = source.type
    if kind == "table":
        return f"{source.schema_name}.{source.name}"
    if kind == "timeseries":
        return source.name
    return "query result"


def _query_of(source: AnySource) -> str | None:
    """The text whose digest the manifest records, and which it never stores."""
    return source.sql if source.type == "query" else None
