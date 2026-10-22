"""Read an uploaded data file into one table of cells, with the metadata the file itself holds."""

from __future__ import annotations

import codecs
import contextlib
import hashlib
import shutil
import tempfile
import zipfile
import zlib
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

import pandas as pd
import pyreadstat
from logos_contract.artifacts import DataSource
from logos_contract.artifacts.dataset import Measure
from logos_engine import StepError

from logos_dataset.codebook import apply_codebook, find_codebook, names_a_column
from logos_dataset.settings import DatasetSettings

DATA_EXTENSIONS = (".csv", ".tsv", ".xlsx", ".sav", ".zsav", ".dta", ".parquet")
_TABLE_EXTENSIONS = (".csv", ".tsv", ".xlsx")
# the data file of a zip: the Platform's rule (a workbook or parquet file is not one)
_ZIP_DATA_EXTENSIONS = (".csv", ".tsv", ".sav", ".zsav", ".dta")
_UNZIP_ERRORS = (RuntimeError, zipfile.BadZipFile, NotImplementedError, zlib.error, EOFError)
_HASH_CHUNK = 1024 * 1024
_CODEBOOK_HEAD_ROWS = 1000  # rows of a candidate read to see whether it can be a codebook
_ENCODINGS = ("utf-8-sig", "cp1252", "latin-1")
_MAX_ZIP_MEMBERS = 20
_TAGS = frozenset("abcdefghijklmnopqrstuvwxyz")
_MEASURES = ("nominal", "ordinal", "scale")


@dataclass
class Loaded:
    """The table as read, and what the file said about it."""

    frame: pd.DataFrame
    source: DataSource
    labels: dict[str, str] = field(default_factory=dict)
    label_sources: dict[str, str] = field(default_factory=dict)
    value_labels: dict[str, dict[str, str]] = field(default_factory=dict)
    user_missing: dict[str, list[str]] = field(default_factory=dict)
    measures: dict[str, Measure] = field(default_factory=dict)
    gaps: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    codebook_match: dict | None = None  # matched count and the unmatched column names

    def to_report(self) -> dict:
        """Everything but the cells: the body of ``ingest.json``."""
        return {
            "source": self.source.model_dump(mode="json"),
            "labels": self.labels,
            "label_sources": self.label_sources,
            "value_labels": self.value_labels,
            "user_missing": self.user_missing,
            "measures": self.measures,
            "gaps": self.gaps,
            "warnings": self.warnings,
            "codebook_match": self.codebook_match,
        }

    @classmethod
    def from_report(cls, frame: pd.DataFrame, report: dict) -> Loaded:
        return cls(
            frame=frame,
            source=DataSource.model_validate(report["source"]),
            labels=report["labels"],
            label_sources=report["label_sources"],
            value_labels=report["value_labels"],
            user_missing=report["user_missing"],
            measures=report["measures"],
            gaps=report["gaps"],
            warnings=report["warnings"],
            codebook_match=report.get("codebook_match"),
        )


def number_text(value: float) -> str:
    """A stored number as text: ``7.0`` is ``7``."""
    return str(int(value)) if float(value).is_integer() else repr(float(value))


def read_dataset(
    path: Path,
    filename: str,
    max_unpacked_bytes: int = DatasetSettings().max_unpacked_bytes,
) -> Loaded:
    """Read ``path``, uploaded as ``filename``; the extension of the name tells the format."""
    ext = PurePosixPath(filename.replace("\\", "/")).suffix.lower()
    if ext != ".zip" and ext not in DATA_EXTENSIONS:
        kinds = ", ".join(e[1:] for e in (*DATA_EXTENSIONS, ".zip"))
        raise StepError("VALIDATION_ERROR", f"{filename} is not a supported file type ({kinds})")
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as handle:  # in chunks: the file is never held whole as bytes
        while chunk := handle.read(_HASH_CHUNK):
            digest.update(chunk)
            size += len(chunk)
    base = {"filename": filename, "sha256": digest.hexdigest(), "size_bytes": size}
    if ext == ".zip":
        return _read_zip(path, filename, base, max_unpacked_bytes)
    return _read_one(path, filename, ext, base)


def _read_table(
    path: Path, ext: str, nrows: int | None = None
) -> tuple[pd.DataFrame, dict, list[str]]:
    """Text, workbook or parquet: the cells, the source fields they add and the gaps.

    ``nrows`` reads only the header and that many rows (text and workbook only)."""
    if ext in (".csv", ".tsv"):
        return _read_text(path, ext, nrows)
    if ext == ".xlsx":
        return _read_xlsx(path, nrows)
    return pd.read_parquet(path), {}, []


def _read_one(path: Path, filename: str, ext: str, base: dict) -> Loaded:
    if ext in (".sav", ".zsav", ".dta"):
        return _read_statistical(path, filename, ext, base)
    try:
        frame, extra, gaps = _read_table(path, ext)
    except Exception as exc:  # any reader failure is a bad upload, not an engine fault
        raise _unreadable(filename, ext[1:], exc) from None
    loaded = Loaded(frame=frame, source=DataSource(format=ext[1:], **base, **extra), gaps=gaps)
    _clean_names(loaded)
    return loaded


def _unreadable(filename: str, fmt: str, reason: object) -> StepError:
    text = " ".join(str(reason).split())[:200] or type(reason).__name__
    return StepError("VALIDATION_ERROR", f"{filename} could not be read as {fmt}: {text}")


# -- text and workbooks ------------------------------------------------------------------


def _detect_encoding(path: Path) -> str:
    """The first of ``_ENCODINGS`` that decodes the whole file, read in chunks."""
    for encoding in _ENCODINGS[:-1]:
        decoder = codecs.getincrementaldecoder(encoding)()
        try:
            with path.open("rb") as handle:
                while chunk := handle.read(_HASH_CHUNK):
                    decoder.decode(chunk)
            decoder.decode(b"", final=True)
        except UnicodeDecodeError:
            continue
        return encoding
    return _ENCODINGS[-1]  # latin-1 decodes every byte


def _with_header(raw: pd.DataFrame) -> pd.DataFrame:
    """Row 0 is the header. Read apart so repeated names stay visible to ``_clean_names``."""
    if raw.empty:
        raise ValueError("the file is empty")
    frame = raw.iloc[1:].reset_index(drop=True)
    frame.columns = ["" if pd.isna(v) else str(v) for v in raw.iloc[0]]
    return frame


def _read_text(
    path: Path, ext: str, nrows: int | None = None
) -> tuple[pd.DataFrame, dict, list[str]]:
    """Comma for csv, tab for tsv: the delimiter the Platform checked the upload with."""
    encoding = _detect_encoding(path)
    delimiter = "\t" if ext == ".tsv" else ","
    options = {
        "sep": delimiter,
        "encoding": encoding,
        "dtype": str,
        "keep_default_na": False,
        "na_filter": False,
        "skip_blank_lines": True,
    }
    head = pd.read_csv(path, header=None, nrows=1, **options)
    if head.empty:
        raise ValueError("the file is empty")
    # ``names`` with ``header=0`` replaces the header row, so no second copy of the table is
    # made to cut the header off; the real names are put back after.
    frame = pd.read_csv(
        path,
        header=0,
        names=range(head.shape[1]),
        nrows=None if nrows is None else nrows,
        **options,
    )
    if not isinstance(frame.index, pd.RangeIndex):  # a row is wider than the header
        raise ValueError("a row has more values than the header")
    frame.columns = ["" if pd.isna(v) else str(v) for v in head.iloc[0]]
    return frame, {"encoding": encoding.removesuffix("-sig"), "delimiter": delimiter}, []


def _filled(sheet: pd.DataFrame) -> int:
    text = sheet.fillna("").astype(str)
    return int((text.apply(lambda column: column.str.strip()) != "").to_numpy().sum())


def _read_xlsx(path: Path, nrows: int | None = None) -> tuple[pd.DataFrame, dict, list[str]]:
    sheets = pd.read_excel(
        path,
        sheet_name=None,
        header=None,
        dtype=str,
        keep_default_na=False,
        na_filter=False,
        nrows=None if nrows is None else nrows + 1,
    )
    if not sheets:
        raise ValueError("the workbook has no sheets")
    cells = {name: _filled(sheet) for name, sheet in sheets.items()}
    used = max(cells, key=lambda name: cells[name])
    filled = [name for name, n in cells.items() if n > 0]
    gaps = [f"workbook has {len(filled)} sheets; used {used}"] if len(filled) > 1 else []
    frame = _with_header(sheets[used].fillna("").astype(str))
    return frame, {"sheet": str(used)}, gaps


# -- SPSS and Stata ----------------------------------------------------------------------


def _read_statistical(path: Path, filename: str, ext: str, base: dict) -> Loaded:
    fmt = ext[1:]
    reader = pyreadstat.read_dta if ext == ".dta" else pyreadstat.read_sav
    try:
        frame, meta = reader(str(path), user_missing=True)
    except Exception as exc:
        raise _unreadable(filename, fmt, exc) from None
    loaded = Loaded(frame=frame, source=DataSource(format=fmt, **base))
    _clean_names(loaded)
    renamed = dict(zip(meta.column_names, loaded.frame.columns, strict=False))
    for old, label in (meta.column_names_to_labels or {}).items():
        if label and str(label).strip():
            loaded.labels[renamed.get(old, old)] = str(label).strip()
            loaded.label_sources[renamed.get(old, old)] = "file"
    for old, mapping in (meta.variable_value_labels or {}).items():
        loaded.value_labels[renamed.get(old, old)] = {_code(k): str(v) for k, v in mapping.items()}
    for old, level in (meta.variable_measure or {}).items():
        if level in _MEASURES:
            loaded.measures[renamed.get(old, old)] = level
    _read_user_missing(loaded, meta, renamed)
    if ext == ".dta":
        _read_tagged_missing(loaded, meta, renamed)
    return loaded


def _code(value: object) -> str:
    return number_text(value) if isinstance(value, int | float) else str(value)


def _read_tagged_missing(loaded: Loaded, meta, renamed: dict[str, str]) -> None:
    """Stata's ``.a``-``.z``: pyreadstat gives the letter, which would mix text into a number
    column. The cell becomes missing and the tag a missing code of the variable (``.a``)."""
    for old, values in (meta.missing_user_values or {}).items():
        tags = [v for v in values if isinstance(v, str) and len(v) == 1 and v in _TAGS]
        name = renamed.get(old, old)
        if not tags or name not in loaded.frame.columns:
            continue
        column = loaded.frame[name]
        if column.dtype == object:
            column = column.where(~column.isin(tags))
            with contextlib.suppress(TypeError, ValueError):  # real text too: only tags go
                column = column.astype(float)
            loaded.frame[name] = column
        codes = loaded.user_missing.setdefault(name, [])
        codes[:] = [c for c in codes if c not in tags]
        codes.extend(f".{t}" for t in tags)


def _read_user_missing(loaded: Loaded, meta, renamed: dict[str, str]) -> None:
    codes: dict[str, list[str]] = {}
    for old, values in (meta.missing_user_values or {}).items():
        codes.setdefault(renamed.get(old, old), []).extend(_code(v) for v in values)
    for old, ranges in (getattr(meta, "missing_ranges", None) or {}).items():
        name = renamed.get(old, old)
        column = loaded.frame[name]
        if not pd.api.types.is_numeric_dtype(column):
            continue
        for bounds in ranges:
            lo, hi = bounds["lo"], bounds["hi"]
            hit = column[(column >= lo) & (column <= hi)].dropna().unique()
            codes.setdefault(name, []).extend(_code(v) for v in sorted(hit))
    loaded.user_missing = {name: list(dict.fromkeys(values)) for name, values in codes.items()}


# -- names -------------------------------------------------------------------------------


def unique_names(columns: Iterable[object]) -> tuple[list[str], list[str]]:
    """Empty names become ``column_<position>``, repeated names ``name__2``, ``name__3``...

    Returns the new names and a gap for each change."""
    used: set[str] = set()
    counter: dict[str, int] = {}
    fixed: list[str] = []
    gaps: list[str] = []
    for position, raw in enumerate(columns):
        name = str(raw).strip()  # the Platform trims header names the same way
        if not name:
            name = f"column_{position}"
            gaps.append(f"column {position} has no name; it is called {name}")
        candidate = name
        while candidate in used:
            counter[name] = counter.get(name, 1) + 1
            candidate = f"{name}__{counter[name]}"
        if candidate != name:
            gaps.append(f"column name {name!r} repeats; a later column is called {candidate}")
        used.add(candidate)
        fixed.append(candidate)
    return fixed, gaps


def _clean_names(loaded: Loaded) -> None:
    loaded.frame.columns, gaps = unique_names(loaded.frame.columns)
    loaded.gaps.extend(gaps)


# -- zip ---------------------------------------------------------------------------------


def _check_member(info: zipfile.ZipInfo) -> None:
    name = info.filename
    parts = PurePosixPath(name.replace("\\", "/")).parts
    if info.flag_bits & 0x1:
        raise StepError("VALIDATION_ERROR", f"zip member {name} is encrypted")
    if name.startswith(("/", "\\")) or ".." in parts or (parts and ":" in parts[0]):
        raise StepError("VALIDATION_ERROR", f"zip member {name} has an unsafe path")


def _skipped(name: str) -> bool:
    """A macOS resource fork or a hidden file. The Platform's rule: ``_is_junk`` in
    ``management.datasets.table_inspection`` (the two services share no code)."""
    path = PurePosixPath(name.replace("\\", "/"))
    return "__MACOSX" in path.parts[:-1] or path.name.startswith(".")


def _extract(archive: zipfile.ZipFile, member: zipfile.ZipInfo, target: Path) -> None:
    """Stream ``member`` to ``target``; the unpacked data never sits in memory."""
    with archive.open(member) as source, target.open("wb") as out:
        shutil.copyfileobj(source, out)


def _read_zip(path: Path, filename: str, base: dict, max_unpacked_bytes: int) -> Loaded:
    try:
        archive = zipfile.ZipFile(path)
    except zipfile.BadZipFile as exc:
        raise _unreadable(filename, "zip", exc) from None
    with archive:
        members = [m for m in archive.infolist() if not m.is_dir()]
        if len(members) > _MAX_ZIP_MEMBERS:
            raise StepError(
                "VALIDATION_ERROR",
                f"{filename} has {len(members)} files; at most {_MAX_ZIP_MEMBERS} are allowed",
            )
        for member in members:
            _check_member(member)
        members = [m for m in members if not _skipped(m.filename)]
        data = sorted(
            (m for m in members if m.filename.lower().endswith(_ZIP_DATA_EXTENSIONS)),
            key=lambda m: m.file_size,
            reverse=True,
        )
        if not data:
            raise StepError("VALIDATION_ERROR", f"{filename} has no data file")
        chosen = data[0]
        if chosen.file_size > max_unpacked_bytes:
            raise StepError(
                "VALIDATION_ERROR",
                f"{chosen.filename} in {filename} is {chosen.file_size} bytes unpacked; "
                f"at most {max_unpacked_bytes} are allowed",
            )
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / PurePosixPath(chosen.filename).name
            try:
                _extract(archive, chosen, target)
            except _UNZIP_ERRORS as exc:
                raise _unreadable(filename, "zip", exc) from None
            ext = target.suffix.lower()
            loaded = _read_one(target, filename, ext, {**base, "member": chosen.filename})
            if len(data) > 1:
                loaded.gaps.append(
                    f"zip has {len(data)} data files; used {chosen.filename} (the largest)"
                )
            tables = _codebook_candidates(
                archive, members, chosen, Path(tmp), loaded, max_unpacked_bytes
            )
        match = None
        try:  # a codebook is help, never a reason to fail the upload
            match = find_codebook(tables, [str(c) for c in loaded.frame.columns])
            if match is not None:
                apply_codebook(loaded, match)
                loaded.source = loaded.source.model_copy(update={"codebook": match.member})
        except Exception as exc:
            member = match.member if match else ", ".join(tables)
            loaded.warnings.append(f"codebook {member} not used: {exc}"[:240])
    return loaded


def _codebook_candidates(
    archive, members, chosen, folder: Path, loaded: Loaded, max_bytes: int
) -> dict[str, pd.DataFrame]:
    tables: dict[str, pd.DataFrame] = {}
    names = [str(c) for c in loaded.frame.columns]
    for member in members:
        ext = PurePosixPath(member.filename).suffix.lower()
        if member.filename == chosen.filename or ext not in _TABLE_EXTENSIONS:
            continue
        target = folder / f"candidate_{len(tables)}{ext}"
        try:
            if member.file_size > max_bytes:
                raise ValueError(f"{member.file_size} bytes unpacked")
            _extract(archive, member, target)
            table = _read_table(target, ext, _CODEBOOK_HEAD_ROWS)[0]
            table.columns = unique_names(table.columns)[0]
            # a long table: read it whole only if it can match
            if len(table) >= _CODEBOOK_HEAD_ROWS:
                if not names_a_column(table, names):
                    continue
                table = _read_table(target, ext)[0]
                table.columns = unique_names(table.columns)[0]
            tables[member.filename] = table
        except Exception as exc:  # an unreadable candidate is only not a codebook
            loaded.warnings.append(f"{member.filename} was skipped as a codebook: {exc}"[:240])
    return tables
