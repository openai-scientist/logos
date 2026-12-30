"""Layer 0 and layer 1. Layer 0 is the file's bytes as received, kept by their sha256 and never
changed. Layer 1 is the same table in parquet with no information lost: a column of a text file is
stored as numbers only when every cell, written back the way the column writes its numbers, gives
the original text again; otherwise it stays text. After writing, layer 1 is read back and compared
cell by cell with the file as read, and any difference refuses the version.

Readers: CSV and TSV (encoding and delimiter detected, header detected), xlsx and xls (the
first sheet the table, every sheet listed, the others kept as documents), sav and dta (value
labels kept; the file's user-missing codes kept as values and listed as declared missing codes),
parquet."""

from __future__ import annotations

import codecs
import csv
import hashlib
import io
import json
import math
import platform
import re
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from importlib import metadata
from itertools import zip_longest
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from logos_data.objects import DatasetVersion
from logos_data.record import StudyRecord
from logos_dataset.facts import FACTS

TEXT_SUFFIXES = {".csv", ".tsv", ".txt", ".data", ".dat", ".tab"}
EXCEL_SUFFIXES = {".xlsx", ".xlsm", ".xls"}
STAT_SUFFIXES = {".sav", ".zsav", ".dta"}
#: Every file ending ``read_file`` reads: the one list of the data files a package may hold.
DATA_SUFFIXES = tuple(
    sorted(TEXT_SUFFIXES | EXCEL_SUFFIXES | STAT_SUFFIXES | {".parquet", ".arff"})
)
_DELIMITERS = ",;\t|"
_SAMPLE_BYTES = 64_000
_INTEGER = re.compile(r"-?(0|[1-9]\d*)")
_INT64_DIGITS = 18  # a whole number of more digits may not fit in int64: it stays text
#: lines of whole numbers written as ``str(int(cell))`` writes them, of at most ``_INT64_DIGITS``
_WHOLE = rf"(?:0|-?[1-9][0-9]{{0,{_INT64_DIGITS - 1}}})"
_NOT_WHOLE = re.compile(rf"(?m)^(?!{_WHOLE}$)")


class ReadError(ValueError):
    """The file cannot be read into a table without losing information."""


class Cells(Sequence):
    """The cells of a text file as written, row by row. They are kept by column as Arrow strings:
    a Python string of its own for each cell costs some fifty bytes beyond its text, which on a
    large file is several times the table itself."""

    def __init__(self, columns: Sequence[Sequence[str]], rows: int) -> None:
        self._columns = [self.kept(c) for c in columns]
        self._rows = rows

    @staticmethod
    def kept(column: Sequence[str]) -> Any:
        """One column as Arrow keeps it; ``Cells.of`` takes them back."""
        import pyarrow as pa

        return pa.array(list(column), type=pa.large_string())

    @classmethod
    def of(cls, kept: list[Any], rows: int) -> Cells:
        cells = cls([], rows)
        cells._columns = kept
        return cells

    def column(self, j: int) -> list[str]:
        return self._columns[j].to_pylist()

    @property
    def nbytes(self) -> int:
        return sum(c.nbytes for c in self._columns)

    def __len__(self) -> int:
        return self._rows

    def __iter__(self) -> Iterator[list[str]]:
        return (list(row) for row in zip(*(c.to_pylist() for c in self._columns), strict=True))

    def __getitem__(self, i):  # type: ignore[override]
        if isinstance(i, slice):
            return [self[k] for k in range(*i.indices(self._rows))]
        return [c[i].as_py() for c in self._columns]

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Sequence):
            return NotImplemented
        if len(other) != self._rows:
            return False
        return all(a == list(b) for a, b in zip(self, other, strict=True))

    __hash__ = None  # type: ignore[assignment]


@dataclass
class Readable:
    """A table read from a file, with what the reader learnt about it."""

    frame: pd.DataFrame
    reader: str
    options: dict[str, Any] = field(default_factory=dict)
    value_labels: dict[str, dict[str, str]] = field(default_factory=dict)
    declared_missing: dict[str, list[str]] = field(default_factory=dict)
    texts: Cells | None = None  # the cells of a text file as written, header excluded
    documents: list[tuple[str, str]] = field(default_factory=list)  # (name, text) read beside it


@dataclass
class Ingested:
    version: DatasetVersion
    readable: Readable

    @property
    def frame(self) -> pd.DataFrame:
        return self.readable.frame


# ---- text files ---------------------------------------------------------------------------------


def encoding_of(data: bytes) -> str:
    """The encoding a text file is read in: a BOM, else UTF-8 when it decodes, else the one
    detected; latin-1 reads anything."""
    if data.startswith(codecs.BOM_UTF8):
        return "utf-8-sig"
    if data.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        return "utf-16"
    try:
        data.decode("utf-8")
        return "utf-8"
    except UnicodeDecodeError:
        pass
    from charset_normalizer import from_bytes

    best = from_bytes(data[: _SAMPLE_BYTES * 4]).best()
    if best is not None:
        try:
            data.decode(best.encoding)
            return best.encoding
        except (UnicodeDecodeError, LookupError):
            pass
    return "latin-1"


def delimiter_of(text: str, suffix: str) -> str:
    """The cell separator of a delimited text file from its first lines: the one that cuts the
    most of them into the same number of cells. The one rule of the upload, the previews and the
    Intake."""
    if suffix == ".tsv":
        return "\t"
    sample = text[:_SAMPLE_BYTES]
    lines = [line for line in sample.splitlines() if line.strip()][:50]
    best, best_score = ",", -1.0
    for candidate in _DELIMITERS:
        widths = [len(row) for row in csv.reader(lines, delimiter=candidate)]
        if not widths or max(widths) < 2:
            continue
        common = max(set(widths), key=widths.count)
        score = widths.count(common) / len(widths) + (common > 1) * 0.001 * common
        if score > best_score:
            best, best_score = candidate, score
    return best


def _is_number_text(text: str) -> bool:
    try:
        return np.isfinite(float(text))
    except ValueError:
        return False


def _has_header(rows: list[list[str]]) -> bool:
    """A first row is a header when one of its cells is a word over a column of numbers (``id``
    over 1, 2, 3, even beside names that are numbers, as years are); when no cell of it is a
    number while a later row holds one; or, with no number anywhere, when every cell is filled."""
    if len(rows) < 2:
        return True
    first = [cell.strip() for cell in rows[0]]
    body = rows[1:51]
    for j, cell in enumerate(first):
        if not cell or _is_number_text(cell):
            continue
        column = [row[j].strip() for row in body if j < len(row) and row[j].strip()]
        if column and sum(map(_is_number_text, column)) >= 0.9 * len(column):
            return True
    if any(_is_number_text(cell) for cell in first):
        return False
    if any(_is_number_text(cell.strip()) for row in body for cell in row):
        return True
    return all(first)


def column_names(header: list[str] | None, width: int) -> tuple[list[str], dict[str, str]]:
    """Unique column names; a missing or repeated name gets a positional one, listed in the map."""
    names: list[str] = []
    renamed: dict[str, str] = {}
    for i in range(width):
        given = header[i].strip() if header is not None and i < len(header) else ""
        name = given if given and given not in names else f"c{i}"
        if header is not None and name != given:
            renamed[name] = given
        names.append(name)
    return names, renamed


def _float_text(value: float, plain_whole: bool) -> str:
    if plain_whole and float(value).is_integer():
        return str(int(value))
    return repr(float(value))


def _column_format(cells: list[str]) -> str:
    """How a column of text cells is stored without loss: ``int``, ``float`` (each number written
    as Python writes a float), ``float_plain`` (whole numbers written without a decimal point) or
    ``text``. An empty cell is missing in every format."""
    present = [c for c in cells if c != ""]
    if not present:
        return "text"
    joined = "\n".join(present)
    # every cell at once: whole numbers as Python writes them, one per line, no cell holding a line
    # break of its own
    if joined.count("\n") == len(present) - 1 and not _NOT_WHOLE.search(joined):
        return "int"  # "-0" is not: as a number it is written "0"
    distinct = list(set(present))  # a cell written alike is read alike: each is read once
    try:
        numbers = [float(c) for c in distinct]
    except ValueError:
        return "text"
    if not all(math.isfinite(n) for n in numbers):
        return "text"
    for plain in (False, True):
        if all(_float_text(n, plain) == c for n, c in zip(numbers, distinct, strict=True)):
            return "float_plain" if plain else "float"
    return "text"


def _typed_column(cells: list[str], form: str) -> pd.Series:
    if form == "int":
        return pd.Series([int(c) if c != "" else None for c in cells], dtype="Int64")
    if form in ("float", "float_plain"):
        return pd.Series([float(c) if c != "" else np.nan for c in cells], dtype="float64")
    return pd.Series([c if c != "" else None for c in cells], dtype="string")


def _cell_text(value: Any, form: str) -> str:
    if value is None or value is pd.NA or (isinstance(value, float) and np.isnan(value)):
        return ""
    if form == "int":
        return str(int(value))
    if form in ("float", "float_plain"):
        return _float_text(float(value), form == "float_plain")
    return str(value)


def column_texts(column: pd.Series, form: str) -> list[str]:
    """Every cell of a typed column written back as text (``_cell_text``), a value that repeats
    written once."""
    values = column.tolist()
    filled = column.dropna()
    if form in ("float", "float_plain") and bool(np.signbit(filled[filled == 0]).any()):
        # "-0.0" and "0.0" are one key, two texts: a zero is written cell by cell
        written = {v: _cell_text(v, form) for v in filled.unique().tolist()}
        return [written.get(v, "") if v else _cell_text(v, form) for v in values]
    written = {v: _cell_text(v, form) for v in filled.unique().tolist()}
    return [written.get(v, "") for v in values]


#: The positions (0-based data rows) of the short rows a reading keeps, beyond their count.
SHORT_ROWS_KEPT = 50


class _Grid:
    """The rows of a text file as they are read, kept by column as Arrow strings a block at a
    time: a Python string for each cell of a large file is several times the file. Empty lines
    before the first row and after the last are no rows."""

    BLOCK = 20_000

    def __init__(self) -> None:
        self.width = 0
        self.lengths: list[int] = []  # the cells of each row as written, 0 for an empty line
        self.blank = 0  # rows with every cell empty
        self.head: list[list[str]] = []  # the first rows, for ``_has_header``
        self._empty = 0  # empty lines since the last row, rows only when another row comes
        self._block: list[list[str]] = []
        self._chunks: list[list[Any]] = []
        self._sizes: list[int] = []

    @property
    def rows(self) -> int:
        return len(self.lengths)

    def add(self, row: list[str]) -> None:
        if not row:
            self._empty += bool(self.lengths)
            return
        for _ in range(self._empty):
            self._put([])
        self._empty = 0
        self._put(row)

    def _put(self, row: list[str]) -> None:
        self.width = max(self.width, len(row))
        self.lengths.append(len(row))
        self.blank += not any(row)
        if len(self.head) < 51:
            self.head.append(row)
        self._block.append(row)
        if len(self._block) == self.BLOCK:
            self._keep()

    def _keep(self) -> None:
        by_column = zip_longest(*self._block, fillvalue="")
        self._chunks.append([Cells.kept(c) for c in by_column])
        self._sizes.append(len(self._block))
        self._block = []

    def columns(self) -> list[Any]:
        """Each column whole; a column a block had no cell of is empty there."""
        import pyarrow as pa

        if self._block:
            self._keep()
        out = []
        for j in range(self.width):
            parts = [
                chunk[j] if j < len(chunk) else Cells.kept([""] * size)
                for chunk, size in zip(self._chunks, self._sizes, strict=True)
            ]
            for chunk in self._chunks:  # each part let go once its column is whole
                if j < len(chunk):
                    chunk[j] = None
            out.append(pa.concat_arrays(parts))
        self._chunks = []
        return out


def read_text(data: bytes, suffix: str, header: bool | None = None) -> Readable:
    """A CSV or TSV file. ``header``: whether its first row names the columns; None guesses
    (``_has_header``). The choice is kept in the options, so every reading again makes it."""
    encoding = encoding_of(data)
    # a character takes at most four bytes: enough of the file for the sample, never all of it
    sample = codecs.getincrementaldecoder(encoding)().decode(data[: 4 * _SAMPLE_BYTES + 4])
    delimiter = delimiter_of(sample, suffix)
    lines = io.TextIOWrapper(io.BytesIO(data), encoding=encoding, newline="")
    grid = _Grid()
    for row in csv.reader(lines, delimiter=delimiter):
        grid.add(row)
    if not grid.rows:
        raise ReadError("the file holds no row")
    width = grid.width
    head = [row if row else [""] * width for row in grid.head]
    header_row = _has_header(head) if header is None else bool(header)
    header = head[0] if header_row else None
    # a row short of cells is read with the missing ones empty, never refused: which rows were
    # short is kept, since the table alone no longer shows it. An empty line between two rows is a
    # row with every cell empty
    first = int(header_row)
    lengths = grid.lengths[first:]
    ragged = [i for i, n in enumerate(lengths) if n not in (0, width)]
    blank = grid.blank - int(header_row and not any(head[0]))
    names, renamed = column_names(header, width)
    rows_read = len(lengths)
    formats: dict[str, str] = {}
    data_columns: dict[str, pd.Series] = {}
    written = [column.slice(first) for column in grid.columns()]
    for name, column in zip(names, written, strict=True):
        cells = column.to_pylist()
        formats[name] = _column_format(cells)
        data_columns[name] = _typed_column(cells, formats[name])
        del cells
    frame = pd.DataFrame(data_columns)
    options = {
        "encoding": encoding,
        "delimiter": delimiter,
        "header": header_row,
        "formats": formats,
        "renamed": renamed,
        "blank_rows": blank,
        **({"short_rows": {"rows": len(ragged), "first": ragged[:SHORT_ROWS_KEPT]}}
           if ragged else {}),
    }  # fmt: skip
    return Readable(frame, "text", options, texts=Cells.of(written, rows_read))


# ---- other formats ------------------------------------------------------------------------------


def _object_text(value: Any) -> str:
    """A cell of a column that mixes kinds, as text that gives the value back: a float as Python
    writes it (``1.5``, ``2.0``), a time in ISO form, anything else as ``str``."""
    if isinstance(value, float | np.floating):
        return repr(float(value))
    if hasattr(value, "isoformat"):
        return value.isoformat()
    return str(value)


def _numeric_objects(frame: pd.DataFrame) -> pd.DataFrame:
    """An object column of plain numbers becomes a number column, one of text a text column; one
    that mixes kinds (numbers and words) is stored as text, each cell written so it reads back."""
    out = {}
    for name in frame.columns:
        column = frame[name]
        present = column.dropna()
        if (
            column.dtype == object
            and len(present)
            and all(
                isinstance(v, int | float | np.integer | np.floating) and not isinstance(v, bool)
                for v in present
            )
        ):
            whole = all(float(v).is_integer() for v in present)
            fits = all(-(2**63) <= v < 2**63 for v in present)
            exact = all(not isinstance(v, int | np.integer) for v in present)
            if whole and fits:
                column = column.astype("Int64")
            elif fits or exact:  # floats keep their value as float64
                column = column.astype("float64")
            else:  # a whole number beyond int64 would lose digits as a float: kept as text
                column = column.map(lambda v: None if pd.isna(v) else str(v)).astype("string")
        elif column.dtype == object and all(isinstance(v, str) for v in present):
            column = column.astype("string")
        elif column.dtype == object:
            column = column.map(lambda v: None if pd.isna(v) else _object_text(v)).astype("string")
        out[str(name)] = column
    return pd.DataFrame(out)


def read_excel(path: Path, sheet: str | None = None) -> Readable:
    """The sheet ``sheet`` (by default the first) as the table; every sheet listed with its shape
    and header, and the text of each other sheet kept beside it (``documents``) for whoever reads
    the data to place: another table, a codebook, notes. No sheet is joined to another."""
    engine = "xlrd" if path.suffix.lower() == ".xls" else "openpyxl"
    every = pd.read_excel(path, sheet_name=None, dtype=object, engine=engine, header=None)
    sheets = [str(s) for s in every]
    if sheet is not None and sheet not in sheets:
        raise ReadError(f"the workbook has no sheet {sheet!r}")
    chosen = sheet if sheet is not None else sheets[0]
    frame = pd.read_excel(path, sheet_name=chosen, dtype=object, engine=engine)
    given = ["" if str(c).startswith("Unnamed:") else str(c) for c in frame.columns]
    names, renamed = column_names(given, frame.shape[1])
    frame.columns = names
    listed = [
        {
            "name": str(name),
            "rows": max(len(cells.dropna(how="all")) - 1, 0),
            "columns": int(cells.shape[1]),
            "header": [] if cells.empty else [_sheet_text(v) for v in cells.iloc[0].tolist()],
        }
        for name, cells in every.items()
    ]
    documents = [
        (
            str(name),
            "\n".join(
                "\t".join(_sheet_text(v) for v in row)
                for row in cells.dropna(how="all").itertuples(index=False)
            ),
        )
        for name, cells in every.items()
        if str(name) != chosen and not cells.dropna(how="all").empty
    ]
    options = {"sheet": chosen, "sheets": listed, "renamed": renamed}
    return Readable(_numeric_objects(frame), "excel", options, documents=documents)


def _sheet_text(value: Any) -> str:
    return "" if value is None or (isinstance(value, float) and np.isnan(value)) else str(value)


def _declared(meta: Any) -> dict[str, list[str]]:
    codes: dict[str, list[str]] = {}
    for name, ranges in (getattr(meta, "missing_ranges", None) or {}).items():
        for r in ranges:
            lo, hi = r.get("lo"), r.get("hi")
            codes.setdefault(name, []).append(
                code_text(lo) if lo == hi else f"{code_text(lo)}..{code_text(hi)}"
            )
    for name, values in (getattr(meta, "missing_user_values", None) or {}).items():
        for v in values:
            text = code_text(v)
            if text not in codes.get(name, []):
                codes.setdefault(name, []).append(text)
    return codes


def code_text(value: Any) -> str:
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


def read_stat(path: Path) -> Readable:
    import pyreadstat

    reader = pyreadstat.read_dta if path.suffix.lower() == ".dta" else pyreadstat.read_sav
    frame, meta = reader(str(path), user_missing=True)
    labels = {
        name: {code_text(code): str(label) for code, label in mapping.items()}
        for name, mapping in (meta.variable_value_labels or {}).items()
    }
    return Readable(
        _numeric_objects(frame),
        "stat",
        {"format": path.suffix.lower().lstrip(".")},
        value_labels=labels,
        declared_missing=_declared(meta),
    )


def read_arff(data: bytes) -> Readable:
    """An OpenML ARFF table; its original bytes remain in layer 0."""
    from scipy.io.arff import ArffError, loadarff

    try:
        rows, _ = loadarff(io.StringIO(data.decode(encoding_of(data))))
        frame = pd.DataFrame(rows)
        for name in frame:
            if rows.dtype[name].kind == "S":
                frame[name] = frame[name].map(
                    lambda value: None if value == b"?" else value.decode("utf-8")
                )
    except (ArffError, ValueError, NotImplementedError, UnicodeError, StopIteration) as error:
        raise ReadError(f"the ARFF table cannot be read: {error}") from error
    return Readable(frame, "arff")


def read_file(path: Path, header: bool | None = None, sheet: str | None = None) -> Readable:
    """``header`` is read by a text file only (``read_text``), ``sheet`` by a workbook only."""
    suffix = path.suffix.lower()
    if suffix in TEXT_SUFFIXES or suffix == "":
        return read_text(path.read_bytes(), suffix, header)
    if suffix in EXCEL_SUFFIXES:
        return read_excel(path, sheet)
    if suffix in STAT_SUFFIXES:
        return read_stat(path)
    if suffix == ".parquet":
        return Readable(pd.read_parquet(path), "parquet")
    if suffix == ".arff":
        return read_arff(path.read_bytes())
    raise ReadError(f"no reader for files ending in {suffix}")


# ---- layer 1 ------------------------------------------------------------------------------------


def readable_of(
    raw_sha256: str,
    suffix: str,
    header: bool | None,
    read: Callable[[], Readable],
) -> Readable:
    """The table read from the raw file ``raw_sha256`` by the reader of ``suffix``: once per
    raw file and reader settings (``FACTS``)."""
    return FACTS.of("readable", (raw_sha256, suffix.lower(), header), read)


def sheet_names(data: bytes, file_name: str) -> list[str]:
    """The sheets of a workbook, in order; none for any other file."""
    if Path(file_name).suffix.lower() not in EXCEL_SUFFIXES:
        return []
    engine = "xlrd" if file_name.lower().endswith(".xls") else "openpyxl"
    with pd.ExcelFile(io.BytesIO(data), engine=engine) as book:
        return [str(s) for s in book.sheet_names]


def frame_sha256(frame: pd.DataFrame) -> str:
    """A sha256 of the table's content: column names, storage types and every cell."""
    head = json.dumps([[str(c), str(frame[c].dtype)] for c in frame.columns]).encode()
    cells = pd.util.hash_pandas_object(frame, index=False).to_numpy().tobytes()
    return hashlib.sha256(head + cells).hexdigest()


def rows_sha256(frame: pd.DataFrame) -> str:
    """A sha256 of the table's rows whatever their order and the order of its columns: the
    column names and storage types, and the sorted hash of every row. A table read again with its
    rows shuffled has the same one."""
    names = sorted(frame.columns, key=str)
    head = json.dumps([[str(c), str(frame[c].dtype)] for c in names]).encode()
    rows = np.sort(pd.util.hash_pandas_object(frame[names], index=False).to_numpy())
    return hashlib.sha256(head + rows.tobytes()).hexdigest()


def _same(a: pd.Series, b: pd.Series) -> np.ndarray:
    both_missing = a.isna().to_numpy() & b.isna().to_numpy()
    if a.dtype == b.dtype and a.dtype != object:
        filled = a.notna().to_numpy() & b.notna().to_numpy()
        equal = a.reset_index(drop=True) == b.reset_index(drop=True)
        return both_missing | (filled & equal.fillna(False).to_numpy(dtype=bool))
    left = a.astype(object).where(a.notna(), None).to_numpy()
    right = b.astype(object).where(b.notna(), None).to_numpy()
    return both_missing | np.array([x == y for x, y in zip(left, right, strict=True)], dtype=bool)


def mismatched_cells(readable: Readable, reread: pd.DataFrame) -> int:
    """Cells of layer 1 read back that differ from the table as read; for a text file, also the
    cells that, written back in their column's format, differ from the file's text."""
    frame = readable.frame
    if list(map(str, reread.columns)) != list(map(str, frame.columns)) or len(reread) != len(frame):
        return max(frame.size, 1)
    bad = sum(int((~_same(frame[c], reread[c])).sum()) for c in frame.columns)
    if readable.texts is not None:
        formats = readable.options["formats"]
        for j, name in enumerate(frame.columns):
            got, want = column_texts(reread[name], formats[name]), readable.texts.column(j)
            if got != want:
                bad += sum(1 for a, b in zip(got, want, strict=True) if a != b)
    return bad


#: The libraries whose version decides a cell or a number of the data core.
LIBRARIES = (
    "pandas",
    "numpy",
    "scipy",
    "scikit-learn",
    "cleanlab",
    "pyarrow",
    "pyreadstat",
    "openpyxl",
    "xlrd",
    "logos-data",
    "logos-dataset",
)


def environment() -> dict[str, str]:
    """The build (the version of the Dataset core that reads and types the file), the Python
    version and each library's version."""
    names = LIBRARIES
    try:
        build = metadata.version("logos-dataset")
    except metadata.PackageNotFoundError:
        build = "absent"
    found = {"build": build, "python": platform.python_version()}
    for name in names:
        try:
            found[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            found[name] = "absent"
    return found


def ingest(
    path: str | Path,
    record: StudyRecord,
    source: str | None = None,
    license: str | None = None,
    header: bool | None = None,
    unreadable: Mapping[str, Any] | None = None,
) -> Ingested:
    """Keep the file as layer 0, read it into layer 1, check layer 1 against the file cell by cell,
    and record the data version (once: the same file and settings give the same version).
    ``header``: whether a text file's first row names its columns (None guesses).
    ``unreadable``: cells of each column an earlier read could not take as values and left empty
    in this file (a platform Intake's ledger), as a count or as ``cells`` and the ``texts`` common
    enough to name; the version keeps them, and the suite reports
    them, since the file itself no longer shows them."""
    path = Path(path)
    data = path.read_bytes()
    raw_sha = hashlib.sha256(data).hexdigest()
    record.keep_raw(raw_sha, path)
    readable = readable_of(raw_sha, path.suffix, header, lambda: read_file(path, header))
    options = {
        **readable.options,
        "file_name": path.name,
        "value_labels": readable.value_labels,
        "declared_missing": readable.declared_missing,
        **({"unreadable_by_column": dict(sorted(unreadable.items()))} if unreadable else {}),
    }
    version = DatasetVersion(
        raw_sha256=raw_sha,
        source=source or path.name,
        license=license,
        reader=readable.reader,
        reader_options=options,
        tier1_sha256=frame_sha256(readable.frame),
        environment=environment(),
        rows=len(readable.frame),
        columns=readable.frame.shape[1],
    )
    known = any(v.id == version.id for v in record.items(DatasetVersion))
    stored = None if known else record.keep_tier1(version.id, readable.frame)

    def check() -> int:
        kept = stored if stored is not None else record.keep_tier1(version.id, readable.frame)
        return mismatched_cells(readable, kept)

    # layer 1 checked against the file once per data version (its id names the bytes, the
    # reader and its settings)
    bad = FACTS.of("tier1_check", version.id, check)
    if bad:
        raise ReadError(f"layer 1 differs from the file in {bad} cells")
    if not known:
        record.append(version)
    if readable.documents:
        from logos_dataset.dictionary import MAX_DOCUMENT, add_document

        for name, text in readable.documents:
            if len(text) <= MAX_DOCUMENT:  # a sheet too long to keep stays listed in the version
                add_document(record, f"{path.name}: {name}", text, "workbook", raw_sha)
    return Ingested(version, readable)
