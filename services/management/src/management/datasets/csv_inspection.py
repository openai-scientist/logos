"""Check that a dataset is a CSV file engines can read."""

import csv
import io
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from itertools import chain
from typing import IO

# The column names are stored and returned with every dataset, so their size is bounded.
MAX_COLUMNS = 2000
MAX_COLUMN_NAME_LENGTH = 200
# Survey free-text answers can exceed the csv module's default of 128 KiB per field (one cell of
# the 2025 Stack Overflow survey is 175 KB). The limit is process-wide; preview reads CSV too.
MAX_FIELD_CHARS = 16 * 1024 * 1024
csv.field_size_limit(MAX_FIELD_CHARS)
# Read after the last line of a file. Inside an open quote it joins the open cell, the only sign
# the reader gives that the quote never closed. Strict parsing would also refuse text after a
# closing quote, which the engines read.
_END_OF_FILE = "end of file"


class InvalidCsv(ValueError):
    """The file is not an acceptable dataset; the message says why."""


class DuplicateColumns(InvalidCsv):
    """Two columns share a name."""


@dataclass(frozen=True, slots=True)
class CsvSummary:
    row_count: int
    column_names: list[str]


def check_header(header: list[str]) -> list[str]:
    """The column names of a header row, or InvalidCsv when they cannot name a dataset's columns."""
    columns = [name.strip() for name in header]
    if len(columns) > MAX_COLUMNS:
        raise InvalidCsv(f"The file has more than {MAX_COLUMNS} columns")
    if any(len(name) > MAX_COLUMN_NAME_LENGTH for name in columns):
        raise InvalidCsv(f"Column names must be at most {MAX_COLUMN_NAME_LENGTH} characters long")
    if any(not name for name in columns):
        raise InvalidCsv("Every column needs a name in the header row")
    if len(set(columns)) != len(columns):
        raise DuplicateColumns("Column names in the header row must be unique")
    return columns


def _records(lines: Iterable[str], delimiter: str) -> Iterator[tuple[int, list[str]]]:
    """Each row of the file with the line it starts on; InvalidCsv at a quote that never closes."""
    reader = csv.reader(chain(lines, [_END_OF_FILE]), delimiter=delimiter)
    start = 1
    for row in reader:
        if row == [_END_OF_FILE]:
            return
        if row and row[-1].endswith(_END_OF_FILE):
            raise InvalidCsv(
                f"Line {start} opens a quote that is never closed, so the lines after it would "
                "be read as one cell. Close or remove the quote on that line, then upload the "
                "file again"
            )
        yield start, row
        start = reader.line_num + 1


def inspect_csv(handle: IO[bytes], delimiter: str = ",") -> CsvSummary:
    """Read the whole file once and return its shape. Leaves the file at position 0."""
    handle.seek(0)
    text = io.TextIOWrapper(handle, encoding="utf-8-sig", newline="")
    try:
        records = _records(text, delimiter)
        first = next(records, None)
        if first is None:
            raise InvalidCsv("The file is empty")
        columns = check_header(first[1])
        rows = 0
        for line, row in records:
            if not row:
                continue
            if len(row) != len(columns):
                raise InvalidCsv(
                    f"Line {line} has {len(row)} values but the header has {len(columns)} columns"
                )
            rows += 1
        if rows == 0:
            raise InvalidCsv("The file has a header row but no data rows")
        return CsvSummary(row_count=rows, column_names=columns)
    except UnicodeDecodeError as exc:
        raise InvalidCsv("The file must be UTF-8 encoded text") from exc
    except csv.Error as exc:
        raise InvalidCsv(f"The file is not valid CSV: {exc}") from exc
    finally:
        # Hand the binary file back to the caller instead of closing it with the wrapper.
        text.detach()
        handle.seek(0)
