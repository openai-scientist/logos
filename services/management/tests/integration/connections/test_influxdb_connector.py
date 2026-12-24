from datetime import timedelta

import pytest

from management.connections.connectors.base import Column, TimeSeriesSource
from management.connections.connectors.http_source import PinnedHttp
from management.connections.connectors.influxdb import (
    InfluxConnector,
    authorization,
    quote_identifier,
)
from management.connections.connectors.network_guard import ResolvedHost
from tests.fakes import FakeInfluxDB
from tests.helpers.connections import DAY, milliseconds_at

HOST = ResolvedHost(hostname="influx.example.com", ip="203.0.113.7", port=8086)
TIME = Column("time", "timestamp", "time")
# A name that would end its quotes and start a statement of its own, were it not escaped.
HOSTILE = 'm"; DROP MEASUREMENT x; --'


def connector(
    server: FakeInfluxDB, secret: dict | None = None, database: str = "bench"
) -> InfluxConnector:
    return InfluxConnector(
        PinnedHttp(
            HOST,
            scheme="https",
            base_path=server.base_path,
            authorization=authorization(secret or {}),
            connect_timeout=1,
            query_timeout=1,
            transport=server.transport,
        ),
        database,
    )


def series(**changes: object) -> TimeSeriesSource:
    form = {
        "type": "timeseries",
        "name": "latency",
        "fields": ["value"],
        "tags": [],
        "start": DAY,
        "end": DAY + timedelta(hours=3),
        "bucket": "1h",
        "aggregate": "sum",
    }
    return TimeSeriesSource.model_validate(form | changes)


def raw(**changes: object) -> TimeSeriesSource:
    return series(**({"bucket": None, "aggregate": None} | changes))


async def read(reader: InfluxConnector, source, max_rows: int | None = None):
    async with reader.open_rows(source, max_rows=max_rows) as stream:
        return stream.columns, [row async for row in stream.rows]


@pytest.mark.parametrize(
    ("name", "quoted"),
    [
        ("cpu", '"cpu"'),
        ("my measurement", '"my measurement"'),
        ('a"b', r'"a\"b"'),
        ("a\\b", r'"a\\b"'),
        # The backslash first: the one that escapes the quote must not be escaped again.
        ('a\\"b', r'"a\\\"b"'),
        ("a\\", r'"a\\"'),
        (HOSTILE, r'"m\"; DROP MEASUREMENT x; --"'),
        ("it's /a regex/ $1", '"it\'s /a regex/ $1"'),
    ],
)
def test_a_name_is_quoted_whatever_it_holds(name: str, quoted: str) -> None:
    assert quote_identifier(name) == quoted


async def test_names_that_try_to_end_their_quotes_are_read_as_names() -> None:
    server = FakeInfluxDB()
    server.write(HOSTILE, {'t"; --': "x"}, {"a\\\"b'": 1.5}, milliseconds_at(0.5))
    reader = connector(server)

    assert [table.name for table in await reader.list_tables("default", search=None, limit=10)] == [
        HOSTILE
    ]
    assert await reader.list_columns("default", HOSTILE) == [
        TIME,
        Column("a\\\"b'", "float", "field"),
        Column('t"; --', "string", "tag"),
    ]
    for source in (
        series(name=HOSTILE, fields=["a\\\"b'"], tags=['t"; --']),
        raw(name=HOSTILE, fields=["a\\\"b'"], tags=['t"; --']),
    ):
        _, rows = await read(reader, source)
        assert [row[1:] for row in rows] == [("x", 1.5)]
    # Each statement carried the name whole: the fake answers one in any other shape, or
    # with a quote out of place, with a parse error.
    listed, *named = server.statements()
    assert listed == "SHOW MEASUREMENTS"
    assert len(named) == 6
    assert all(r'"m\"; DROP MEASUREMENT x; --"' in statement for statement in named)
