"""A run whose Intake the core reads otherwise today is still read, from the version published
with the same table; without one, the refusal says the data can no longer be read."""

from types import SimpleNamespace
from uuid import uuid4

import pytest
from logos_dataset.intake import build_intake

from management.infra.file_store import LocalFileStore
from management.workspace.data import tables
from management.workspace.data.jobs import refusal

RAW = b"person,hours\na,1\nb,2\nc,3\n"


class Session:
    """The two reads ``parent_table`` makes: the raw version, and the published copies."""

    def __init__(self, raw, copies):
        self.raw, self.copies = raw, copies

    async def get(self, _model, _id):
        return self.raw

    async def scalars(self, _query):
        return self.copies


async def _stored(store, key, data):
    async def chunks():
        yield data

    await store.put(key, chunks())


@pytest.fixture
async def recorded(tmp_path):
    store = LocalFileStore(tmp_path)
    earlier = build_intake(RAW, "table.csv", header=True)
    # the file reads otherwise than the Intake recorded
    await _stored(store, "raw/table.csv", RAW.replace(b"3", b"4"))
    await _stored(store, "published.parquet", earlier.table_bytes())
    intake = SimpleNamespace(
        id=uuid4(), dataset_id=uuid4(), parent_version_id=uuid4(), layout="file", kind="intake",
        sheet="", source_details={}, output_sha256=earlier.output_sha256,
    )  # fmt: skip
    return store, SimpleNamespace(storage_key="raw/table.csv"), intake, earlier.table_bytes()


@pytest.mark.asyncio
async def test_the_table_comes_from_the_version_published_with_it(recorded):
    store, raw, intake, table = recorded
    copy = SimpleNamespace(storage_key="published.parquet")
    assert await tables.parent_table(Session(raw, [copy]), store, intake) == table
    # the raw file gone altogether is answered the same way
    gone = SimpleNamespace(storage_key="raw/gone.csv")
    assert await tables.parent_table(Session(gone, [copy]), store, intake) == table


@pytest.mark.asyncio
async def test_a_copy_that_holds_another_table_is_not_taken(recorded):
    store, raw, intake, _ = recorded
    other = build_intake(b"person,hours\na,9\n", "table.csv", header=True)
    await _stored(store, "other.parquet", other.table_bytes())
    copies = [
        SimpleNamespace(storage_key="other.parquet"),
        SimpleNamespace(storage_key="gone.parquet"),
    ]
    with pytest.raises(tables.ParentUnreadable):
        await tables.parent_table(Session(raw, copies), store, intake)


def test_a_table_that_is_not_read_is_told_apart_from_a_missing_column():
    missing = refusal(KeyError("a" * 64))
    assert (missing.status_code, missing.code) == (409, "TABLE_UNREADABLE")
    assert "a" * 64 not in missing.message
    column = refusal(KeyError("hours"))
    assert (column.code, column.message) == ("DATA_REFUSED", "no column hours")
