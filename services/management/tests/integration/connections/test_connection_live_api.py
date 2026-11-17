from datetime import UTC, datetime, timedelta

import pytest
from httpx import AsyncClient
from sqlalchemy import select

from management.connections.connectors.timeseries import BUCKET_SECONDS, time_text
from management.datasets.models import Dataset
from tests.fakes import FakeInfluxDB, FakePrometheus
from tests.helpers.connections import (
    connected_prometheus,
    with_prometheus,
)
from tests.helpers.harness import Harness
from tests.helpers.identity import mutation_headers

VIEW = {"name": "ticks", "fields": [], "tags": [], "aggregate": "count", "last": "1h"}
TIME = {"name": "time", "type": "timestamp", "role": "time"}
VALUE = {"name": "value", "type": "float", "role": "field"}
# Where the two hosts of a live metric stand, and how often each one ticks.
HOSTS = {"a": 5, "b": 15}


def ticking(server: FakePrometheus | FakeInfluxDB, back: int = 90_000) -> None:
    """A metric with a sample every few seconds from a day ago until a while from now, so
    every bucket of any live view holds some, whenever the test runs."""
    now = datetime.now(UTC).replace(microsecond=0)
    for host, every in HOSTS.items():
        moments = [now + timedelta(seconds=seconds) for seconds in range(-back, 600, every)]
        if isinstance(server, FakePrometheus):
            server.add(
                "ticks", {"host": host}, [(round(at.timestamp() * 1000), 1.0) for at in moments]
            )
        else:
            for at in moments:
                server.write("ticks", {"host": host}, {"value": 1.0}, at.timestamp() * 1000)


async def live(client: AsyncClient, session: dict, url: str, **changes: object):
    return await client.post(
        f"{url}/live", json=VIEW | changes, headers=mutation_headers(session["csrf_token"])
    )


def moment(text: str) -> datetime:
    assert text.endswith("Z"), text
    return datetime.fromisoformat(text)


@pytest.mark.parametrize(
    ("last", "bucket", "points"),
    [("15m", "15s", 60), ("1h", "1m", 60), ("6h", "5m", 72), ("24h", "15m", 96)],
)
async def test_a_live_view_is_the_whole_buckets_of_the_span_that_ends_now(
    harness: Harness, last: str, bucket: str, points: int
) -> None:
    server = with_prometheus(harness)
    ticking(server)
    size = timedelta(seconds=BUCKET_SECONDS[bucket])
    async with harness.client() as client:
        session, _, url = await connected_prometheus(harness, client)

        before = datetime.now(UTC)
        shown = await live(client, session, url, last=last)
        after = datetime.now(UTC)

        assert shown.status_code == 200, shown.text
        data = shown.json()["data"]
        start, end = moment(data["start"]), moment(data["end"])
        # The last bucket that had ended when the server was asked.
        assert before - size < end <= after
        assert end.timestamp() % size.total_seconds() == 0
        assert end - start == size * points
        assert data["bucket"] == bucket
        assert data["columns"] == [TIME, VALUE]
        assert data["truncated"] is False
        # One row for each bucket, the first at the start and none for the one being filled.
        assert [row[0] for row in data["rows"]] == [
            time_text(start + size * index) for index in range(points)
        ]
        per_bucket = sum(size.total_seconds() / every for every in HOSTS.values())
        assert {row[1] for row in data["rows"]} == {str(round(per_bucket))}
        asked = server.queries()[-1]
        assert asked["step"] == str(BUCKET_SECONDS[bucket])
        assert f"[{bucket}]" in asked["query"]

    # Nothing is kept of what was shown.
    async with harness.factory() as db:
        assert list(await db.scalars(select(Dataset))) == []
