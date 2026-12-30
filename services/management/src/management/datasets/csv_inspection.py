"""Check that a dataset is a CSV file engines can read."""

import codecs
import csv
import io
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from itertools import chain
from typing import IO, Any

from logos_dataset.layers import SHORT_ROWS_KEPT, column_names, encoding_of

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
    #: what the file holds that a plain UTF-8 CSV would not, kept as found: ``encoding`` (when not
    #: UTF-8) and ``renamed_columns`` (each positional name given to a missing or repeated one,
    #: with the name the header gave); of a workbook, the ``sheet`` read and all its ``sheets``
    exceptions: dict[str, Any] = field(default_factory=dict)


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


#: What files that are no text table start with, and what a person calls them.
_OTHER_FILES = (
    (b"%PDF", "a PDF"),
    (b"PK\x03\x04", "an Excel, Word or zip file"),
    (b"\xd0\xcf\x11\xe0", "an old Excel or Word file"),
    (b"\x89PNG", "an image"),
    (b"\xff\xd8\xff", "an image"),
    (b"GIF8", "an image"),
    (b"\x1f\x8b", "a compressed file"),
)
_UTF16 = (codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)


def refuse_other_file(head: bytes) -> None:
    """InvalidCsv when a file with a text table's name starts like another kind of file: nearly
    any bytes can be split into rows, so reading it would make a dataset of noise."""
    for start, kind in _OTHER_FILES:
        if head.startswith(start):
            raise InvalidCsv(
                f"This is {kind} with the name of a text table. Save the table itself as CSV, "
                "then upload that file"
            )
    if b"\0" in head and not head.startswith(_UTF16):
        if head.startswith(b"PAR1"):  # alone, this may be the name of a column
            raise InvalidCsv("This is a Parquet file with the name of a text table")
        raise InvalidCsv("This file is not text, so it holds no CSV table")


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


def named_header(header: list[str]) -> tuple[list[str], dict[str, str]]:
    """The column names of an uploaded file's header row as the dataset engine reads them: a
    missing or repeated name gets a positional one (``column_names``), listed with the name
    the header gave. InvalidCsv only when the header is too large to keep."""
    given = [name.strip() for name in header]
    if len(given) > MAX_COLUMNS:
        raise InvalidCsv(f"The file has more than {MAX_COLUMNS} columns")
    if any(len(name) > MAX_COLUMN_NAME_LENGTH for name in given):
        raise InvalidCsv(f"Column names must be at most {MAX_COLUMN_NAME_LENGTH} characters long")
    return column_names(given, len(given))


def _encoding(handle: IO[bytes]) -> str:
    """UTF-8 when the whole file decodes as it, else the encoding the engine detects."""
    handle.seek(0)
    decoder = codecs.getincrementaldecoder("utf-8")()
    try:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            decoder.decode(chunk)
        decoder.decode(b"", final=True)
        return "utf-8-sig"
    except UnicodeDecodeError:
        handle.seek(0)
        return encoding_of(handle.read())
    finally:
        handle.seek(0)


def inspect_csv(handle: IO[bytes], delimiter: str = ",") -> CsvSummary:
    """Read the whole file once and return its shape, with what it holds that a plain UTF-8 CSV
    would not (``CsvSummary.exceptions``): a file in another encoding, a header with a
    missing or repeated name, or rows short of cells, is taken and its exceptions kept. Leaves
    the file at position 0."""
    handle.seek(0)
    refuse_other_file(handle.read(8192))
    encoding = _encoding(handle)
    text = io.TextIOWrapper(handle, encoding=encoding, newline="")
    try:
        records = _records(text, delimiter)
        first = next(records, None)
        if first is None:
            raise InvalidCsv("The file is empty")
        header = first[1]
        named_header(header)  # a header too large to keep is refused before reading on
        # an empty line between two rows is a row with every cell empty, as the engine counts it;
        # the empty lines after the last row are none
        widths, empty = [], 0
        for _line, row in records:
            if not row:
                empty += 1
                continue
            widths += [0] * empty + [len(row)]
            empty = 0
        if not widths:
            raise InvalidCsv("The file has a header row but no data rows")
        # a row of another number of cells is read as the engine reads it (``read_text``): to
        # the widest row, its missing cells empty; kept as an exception, never refused
        width = max(len(header), *widths)
        short = [i for i, w in enumerate(widths) if w not in (0, width)]
        columns, renamed = named_header(header + [""] * (width - len(header)))
        exceptions: dict[str, Any] = {}
        if short:
            exceptions["short_rows"] = {"rows": len(short), "first": short[:SHORT_ROWS_KEPT]}
        if encoding != "utf-8-sig":
            exceptions["encoding"] = encoding
        if renamed:
            exceptions["renamed_columns"] = renamed
        return CsvSummary(row_count=len(widths), column_names=columns, exceptions=exceptions)
    except UnicodeDecodeError as exc:
        raise InvalidCsv(f"The file cannot be read as {encoding} text") from exc
    except csv.Error as exc:
        raise InvalidCsv(f"The file is not valid CSV: {exc}") from exc
    finally:
        # Hand the binary file back to the caller instead of closing it with the wrapper.
        text.detach()
        handle.seek(0)
