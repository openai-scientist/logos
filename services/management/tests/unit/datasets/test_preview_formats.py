import io
import zipfile

import pandas as pd
import pyreadstat
import pytest

from management.datasets.csv_inspection import inspect_csv
from management.datasets.preview import read_rows
from management.infra.file_store import LocalFileStore

FRAME = pd.DataFrame({"age": [21, 34, None], "group": ["a", "b", "c"]})


async def _stored(tmp_path, name: str, content: bytes) -> tuple[LocalFileStore, str]:
    store = LocalFileStore(tmp_path / "store")

    async def chunks():
        yield content

    await store.put(name, chunks())
    return store, name


def _sav(tmp_path) -> bytes:
    path = tmp_path / "t.sav"
    pyreadstat.write_sav(FRAME, str(path))
    return path.read_bytes()


def _zip(members: dict[str, bytes]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, content in members.items():
            archive.writestr(name, content)
    return buffer.getvalue()


async def test_tsv_preview_splits_on_tabs(tmp_path):
    store, key = await _stored(tmp_path, "v/original.tsv", b"a\tb\n1\t2\n3\t4\n")
    assert await read_rows(store, key, 1) == (["a", "b"], [["1", "2"]])


@pytest.mark.parametrize("wrap", [False, True])
async def test_spss_preview_reads_rows_as_strings(tmp_path, wrap):
    content = _sav(tmp_path)
    if wrap:
        content = _zip({"codebook.csv": b"qname,question\nage,Age\n", "data.sav": content})
    store, key = await _stored(tmp_path, "v/original" + (".zip" if wrap else ".sav"), content)
    columns, rows = await read_rows(store, key, 10)
    assert columns == ["age", "group"]
    assert rows == [["21", "a"], ["34", "b"], ["", "c"]]


async def test_zip_csv_preview_uses_the_largest_data_member(tmp_path):
    content = _zip({"schema.csv": b"q\nx\n", "results.csv": b"id,score\n1,5\n2,6\n3,7\n"})
    store, key = await _stored(tmp_path, "v/original.zip", content)
    assert await read_rows(store, key, 2) == (["id", "score"], [["1", "5"], ["2", "6"]])


def test_a_cell_longer_than_the_csv_default_limit_is_read():
    long = "x" * 200_000
    summary = inspect_csv(io.BytesIO(f"id,comment\n1,{long}\n".encode()))
    assert summary.row_count == 1
