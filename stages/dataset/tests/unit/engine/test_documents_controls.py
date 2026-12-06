"""Which documentation a model may read, and what a passage has to say to back a rule."""

import io
import zipfile

import pandas as pd
import pytest

from logos_dataset import documents
from tests.support import call, prepared

TAB_ROWS = "\n".join(f"{i}\t{i * 2}\t{i * 3}" for i in range(30))


@pytest.fixture
def ws(tmp_path):
    return prepared(tmp_path, validation=False)[1]


def test_document_reader_returns_an_empty_inventory(tmp_path):
    ctx, ws = prepared(tmp_path, validation=False)
    result = call(ctx, ws, "read_document", query="Pay")
    assert result["ok"] and result["documents"] == [] and result["passages"] == []


def _read(name, content, kind="document"):
    return documents.stored([documents.Member(name, kind, content)], 99999)


def _xlsx(frame):
    out = io.BytesIO()
    frame.to_excel(out, index=False)
    return out.getvalue()


@pytest.mark.parametrize(
    ("name", "content"),
    [
        ("responses.csv", b"id,age\n1,30\n2,40\n"),
        ("responses.xlsx", _xlsx(pd.DataFrame({"id": [1, 2], "age": [30, 40]}))),
        ("raw_answers.txt", TAB_ROWS.encode()),
    ],
    ids=["csv", "xlsx", "tabbed_text"],
)
def test_documentation_that_may_hold_rows_is_a_gap_and_no_text(name, content):
    records, gaps = _read(name, content)
    assert records == [] and "may hold data rows" in gaps[0]


def _zip(tmp_path, **members):
    path = tmp_path / "data.zip"
    with zipfile.ZipFile(path, "w") as archive:
        for name, content in members.items():
            archive.writestr(name.replace("__", "."), content)
    return path
