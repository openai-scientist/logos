"""A file named like a text table that is another kind of file, and rows wider than the header."""

import io

import pytest

from management.datasets.csv_inspection import InvalidCsv, inspect_csv
from management.datasets.preview import _text_rows


@pytest.mark.parametrize(
    ("content", "said"),
    [
        (b"%PDF-1.7\n1 0 obj\n<< /Type /Catalog >>\n", "a PDF"),
        (b"PK\x03\x04\x14\x00\x06\x00", "Excel"),
        (b"PAR1\x15\x04\x15\x00a,b\n", "Parquet"),
        (b"a,b\n1,\x00\x01\x02\n", "not text"),
    ],
)
def test_a_renamed_file_is_refused_by_what_it_is(content, said):
    with pytest.raises(InvalidCsv, match=said):
        inspect_csv(io.BytesIO(content))


@pytest.mark.parametrize(
    "content",
    [b"PAR1,score\n1,2\n", b"\xef\xbb\xbfa,b\n1,2\n", "a,b\n1,2\n".encode("utf-16")],
)
def test_a_text_table_is_still_read(content):
    assert inspect_csv(io.BytesIO(content)).row_count == 1


def test_rows_wider_or_shorter_than_the_header_are_shown():
    names, rows = _text_rows(b"a,b\n1,2,3\n4\n", True, ".csv", 10)
    assert len(names) == 3 and names[:2] == ["a", "b"]
    assert rows == [["1", "2", "3"], ["4", "", ""]]
