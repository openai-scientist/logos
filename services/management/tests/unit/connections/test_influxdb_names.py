from datetime import UTC, datetime, timedelta

import pytest

from management.connections.connectors.base import TimeSeriesSource
from management.connections.connectors.influxdb import influxql

DAY = datetime(2026, 1, 1, tzinfo=UTC)


@pytest.mark.parametrize("bucket", [("1h", "sum"), (None, None)])
def test_a_name_never_ends_its_quotes_in_a_statement(bucket) -> None:
    source = TimeSeriesSource.model_validate(
        {
            "type": "timeseries",
            "name": 'm"; DROP MEASUREMENT x; --',
            "fields": ['a\\"b'],
            "tags": ["t\\"],
            "start": DAY,
            "end": DAY + timedelta(hours=3),
            "bucket": bucket[0],
            "aggregate": bucket[1],
        }
    )
    statement = influxql(source)
    assert statement is not None
    assert r'FROM "m\"; DROP MEASUREMENT x; --" WHERE' in statement
    # the backslash first: the one that escapes the quote is not escaped again
    assert r'"a\\\"b"' in statement and r'"t\\"' in statement
