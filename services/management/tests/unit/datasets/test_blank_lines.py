"""An upload counts its rows as the data stage does, blank lines too."""

import io

import pytest
from logos_dataset.layers import read_text

from management.datasets.csv_inspection import inspect_csv
from management.datasets.preview import _text_rows


@pytest.mark.parametrize(
    ("data", "rows"),
    [
        (b"a,b\n1,2\n\n3,4\n", 3),  # an empty line between two rows is an empty row
        (b"a,b\n1,2\n3,4\n\n\n", 2),  # those after the last row are none
        (b"a,b\n1,2\n\n3\n", 3),  # and it is no row short of cells
    ],
)
def test_a_blank_line_counts_as_the_engine_counts_it(data: bytes, rows: int) -> None:
    found = inspect_csv(io.BytesIO(data))
    assert found.row_count == rows == len(read_text(data, ".csv", header=True).frame)
    shown = _text_rows(data, True, ".csv", 50)[1]
    assert len(shown) == rows and all(len(row) == 2 for row in shown)
    if b"\n3\n" in data:
        assert found.exceptions["short_rows"] == {"rows": 1, "first": [2]}
