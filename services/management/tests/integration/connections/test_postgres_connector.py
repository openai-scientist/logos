import asyncio
import os

import pytest
from sqlalchemy.engine import make_url

from management.connections.connectors.base import ConnectorError, QuerySource, TableSource
from management.connections.connectors.network_guard import ResolvedHost
from management.connections.connectors.postgres import PostgresConnector
from management.connections.connectors.values import to_text
from tests.helpers.connections import direct, sample_schema, tcp_server


def connector(
    port: int, *, hostname: str = "db.example.test", ssl_mode: str = "disable", deadline: float = 5
) -> PostgresConnector:
    return PostgresConnector(
        ResolvedHost(hostname=hostname, ip="127.0.0.1", port=port),
        {"username": "reader", "database": "analytics", "ssl": ssl_mode},
        {"password": "s3cret-value"},
        connect_timeout=deadline,
        query_timeout=deadline,
    )


async def reason_of(target: PostgresConnector) -> str:
    with pytest.raises(ConnectorError) as raised:
        await target.test()
    # Nothing the driver said, and no credential, reaches the caller.
    assert "s3cret-value" not in raised.value.message
    assert raised.value.__cause__ is None
    return raised.value.reason


def test_a_server_without_tls_is_refused_unless_tls_is_disabled(run) -> None:
    async def scenario() -> None:
        async def refuses_tls(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
            await reader.readexactly(8)
            writer.write(b"N")
            await writer.drain()
            writer.close()

        async with tcp_server(refuses_tls) as port:
            assert await reason_of(connector(port, ssl_mode="require")) == "tls_unavailable"

    run(scenario())


@pytest.fixture
def postgres_url():
    database_url = os.environ.get("PLATFORM_POSTGRES_TEST_URL")
    if not database_url:
        pytest.skip("PLATFORM_POSTGRES_TEST_URL is not configured")
    return make_url(database_url)


def real_connector(url, query_timeout: float = 5, **overrides: str) -> PostgresConnector:
    values = {
        "username": url.username,
        "database": url.database,
        "password": url.password or "",
        **overrides,
    }
    return PostgresConnector(
        ResolvedHost(hostname=url.host, ip=url.host, port=url.port or 5432),
        {"username": values["username"], "database": values["database"], "ssl": "disable"},
        {"password": values["password"]},
        connect_timeout=5,
        query_timeout=query_timeout,
    )


async def read(target: PostgresConnector, source, *, max_rows: int | None):
    async with target.open_rows(source, max_rows=max_rows) as stream:
        rows = [[to_text(value) for value in row] async for row in stream.rows]
        return [(column.name, column.type) for column in stream.columns], rows


async def reason_and_message(target: PostgresConnector, source) -> tuple[str, str]:
    with pytest.raises(ConnectorError) as raised:
        await read(target, source, max_rows=10)
    return raised.value.reason, raised.value.message


def query(sql: str) -> QuerySource:
    return QuerySource(type="query", sql=sql)


@pytest.mark.db
def test_rows_are_read_from_a_table_or_a_query_and_nothing_can_be_written(
    run, postgres_url
) -> None:
    async def scenario() -> None:
        target = real_connector(postgres_url)
        async with sample_schema(postgres_url) as schema:

            def table(name: str) -> TableSource:
                return TableSource(type="table", schema=schema, name=name)

            columns, rows = await read(target, table("orders"), max_rows=None)
            assert columns == [
                ("id", "integer"),
                ("note", "text"),
                ("amount", "numeric"),
                ("tags", "text[]"),
                ("payload", "jsonb"),
                ("placed_on", "date"),
            ]
            assert len(rows) == 250
            assert sorted(rows, key=lambda row: int(row[0]))[0] == [
                "1",
                "note 1",
                "1.50",
                '["a","b"]',
                '{"k": 1}',
                "2026-01-02",
            ]
            assert len((await read(target, table("orders"), max_rows=3))[1]) == 3
            assert await read(target, table("order_totals"), max_rows=5) == (
                [("orders", "bigint")],
                [["250"]],
            )
            # The name is quoted as a whole: it cannot end the identifier and start SQL.
            assert await read(target, table('we"ird name'), max_rows=5) == (
                [('the "col"', "text")],
                [["found"]],
            )
            injected = table('orders"; DROP TABLE orders; --')
            assert (await reason_and_message(target, injected))[0] == "source_not_found"
            assert (await reason_and_message(target, table("nothing_here")))[0] == (
                "source_not_found"
            )

            newest = query(f"SELECT id, note FROM {schema}.orders ORDER BY id DESC")
            assert await read(target, newest, max_rows=2) == (
                [("id", "integer"), ("note", "text")],
                [["250", "note 250"], ["249", "note 249"]],
            )

            orders = f"{schema}.orders"
            refused = {
                f"INSERT INTO {orders} (id) VALUES (999) RETURNING id": "read-only transaction",
                f"DELETE FROM {orders} RETURNING id": "read-only transaction",
                f"SELECT 1; DELETE FROM {orders}": "multiple commands",
                f"DELETE FROM {orders}": "does not return rows",
                f"CREATE TABLE {schema}.made_by_a_preview (id integer)": "does not return rows",
                "COMMIT": "does not return rows",
                "SELEC 1": "syntax error",
                f"SELECT * FROM {schema}.nothing_here": "does not exist",
            }
            for sql, expected in refused.items():
                reason, message = await reason_and_message(target, query(sql))
                assert reason == "query_failed", sql
                assert expected in message, (sql, message)

            async with direct(postgres_url) as check:
                assert await check.fetchval(f"SELECT count(*) FROM {orders}") == 250
                made = await check.fetchval("SELECT to_regclass($1)", f"{schema}.made_by_a_preview")
                assert made is None

    run(scenario())
