"""Read bounded columns for package relation suggestions and cache persisted results."""

import hashlib
import json
import math
import sqlite3
import tempfile
from collections import Counter
from pathlib import Path

import pandas as pd
import pyreadstat
from fastapi.concurrency import run_in_threadpool
from logos_dataset.combine import _keys
from logos_dataset.layers import _column_format, _numeric_objects, _typed_column, delimiter_of
from logos_dataset.relations import detect_relations
from openpyxl import load_workbook

from management.core.errors import APIError

# Bound retained key cells across the whole package; larger tables use a prefix sample.
MAX_KEY_CELLS = 1_000_000
TYPE_SAMPLE_ROWS = 100
# Bound in-memory unique key strings across all indexed columns; excess spills to temp SQLite.
MAX_INMEM_KEYS = MAX_KEY_CELLS
_SPILL_BATCH = 4096
_SQLITE_IN_CHUNK = 900


def _finite_float(text: str) -> float | None:
    try:
        value = float(text)
    except ValueError:
        return None
    if not math.isfinite(value):
        return None
    return 0.0 if value == 0.0 else value


def _sql_float_text(value: float) -> str:
    return str(0.0 if value == 0.0 else value)


def relations_inputs_sha256(resources) -> str:
    """Stable digest of the resource inputs that determine relation suggestions."""
    payload = [
        {
            "name": resource.name,
            "sha256": resource.sha256,
            "format": resource.format,
            "row_count": resource.row_count,
            "column_names": resource.column_names,
        }
        for resource in sorted(resources, key=lambda item: item.name)
    ]
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(canonical).hexdigest()


def relations_cache_envelope(version_id, resources, result: dict) -> dict:
    """Wrap a relation suggestion with the version and input fingerprint that produced it."""
    return {
        "version_id": str(version_id),
        "inputs_sha256": relations_inputs_sha256(resources),
        "max_key_cells": MAX_KEY_CELLS,
        "result": result,
    }


def cached_relations(version, resources) -> dict | None:
    """Return the persisted relation suggestion when it matches this version and its resources."""
    stored = version.relation_suggestions
    if not isinstance(stored, dict):
        return None
    if (
        stored.get("version_id") != str(version.id)
        or stored.get("inputs_sha256") != relations_inputs_sha256(resources)
        or stored.get("max_key_cells") != MAX_KEY_CELLS
    ):
        return None
    result = stored.get("result")
    return result if isinstance(result, dict) else None


class KeyIndexPool:
    """Shared memory budget and lazy disk-backed SQLite fallback for bounded key indexes."""

    def __init__(self, max_inmem_keys: int = MAX_INMEM_KEYS) -> None:
        self._remaining = max_inmem_keys
        self._tmp_dir: tempfile.TemporaryDirectory | None = None
        self._db: sqlite3.Connection | None = None
        self._table_counter = 0

    def take(self, count: int) -> bool:
        if self._remaining >= count:
            self._remaining -= count
            return True
        return False

    def next_table(self) -> tuple[sqlite3.Connection, str]:
        if self._db is None:
            self._tmp_dir = tempfile.TemporaryDirectory(prefix="logos-relation-keys-")
            self._db = sqlite3.connect(str(Path(self._tmp_dir.name) / "keys.sqlite"))
            self._db.execute("PRAGMA synchronous = OFF")
            self._db.execute("PRAGMA journal_mode = MEMORY")
            self._db.execute("PRAGMA temp_store = MEMORY")
        name = f"keys_{self._table_counter}"
        self._table_counter += 1
        self._db.execute(f'CREATE TABLE "{name}" (value TEXT PRIMARY KEY) WITHOUT ROWID')
        return self._db, name

    def close(self) -> None:
        if self._db is not None:
            self._db.close()
            self._db = None
        if self._tmp_dir is not None:
            self._tmp_dir.cleanup()
            self._tmp_dir = None

    def __enter__(self) -> "KeyIndexPool":
        return self

    def __exit__(self, *_exc) -> None:
        self.close()


class BoundedKeySet:
    """Track full-column uniqueness and membership for one key column in bounded memory."""

    def __init__(self, pool: KeyIndexPool) -> None:
        self._pool = pool
        self._values: set[str] | None = set()
        self._db: sqlite3.Connection | None = None
        self._table: str | None = None
        self._buffer: list[str] = []
        self.unique = True
        self._dup_numeric = False
        self._num_cache: tuple[bool, set[float] | str] | None = None

    def _spill(self) -> None:
        db, table = self._pool.next_table()
        self._db = db
        self._table = table
        if self._values:
            db.executemany(
                f'INSERT OR IGNORE INTO "{table}" VALUES (?)',
                ((value,) for value in self._values),
            )
        self._values = None

    def _flush(self) -> None:
        if not self._buffer or self._db is None or self._table is None:
            return
        batch = self._buffer
        self._buffer = []
        if not self._dup_numeric:
            seen_num: set[str] = set()
            numeric_candidates: list[str] = []
            for item in batch:
                if _finite_float(item) is not None:
                    if item in seen_num:
                        self._dup_numeric = True
                        break
                    seen_num.add(item)
                    numeric_candidates.append(item)
            if not self._dup_numeric and numeric_candidates:
                for start in range(0, len(numeric_candidates), _SQLITE_IN_CHUNK):
                    chunk = numeric_candidates[start : start + _SQLITE_IN_CHUNK]
                    placeholders = ",".join("?" for _ in chunk)
                    row = self._db.execute(
                        f'SELECT 1 FROM "{self._table}" WHERE value IN ({placeholders}) LIMIT 1',
                        chunk,
                    ).fetchone()
                    if row is not None:
                        self._dup_numeric = True
                        break
        before = self._db.total_changes
        self._db.executemany(
            f'INSERT OR IGNORE INTO "{self._table}" VALUES (?)',
            ((value,) for value in batch),
        )
        if self._db.total_changes - before != len(batch):
            self.unique = False

    def add(self, raw: str) -> None:
        if not raw:
            return
        value = raw.strip()
        if self._values is not None:
            if value in self._values:
                self.unique = False
                if not self._dup_numeric and _finite_float(value) is not None:
                    self._dup_numeric = True
                return
            if self._pool.take(1):
                self._values.add(value)
                return
            self._spill()
        self._buffer.append(value)
        if len(self._buffer) >= _SPILL_BATCH:
            self._flush()

    def add_series(self, series: pd.Series) -> None:
        for value in _keys(series, False).dropna():
            self.add(str(value))

    def _sqlite_count_matches(self, table: str, counts: Counter) -> int:
        if not counts or self._db is None:
            return 0
        keys = list(counts)
        matches = 0
        for start in range(0, len(keys), _SQLITE_IN_CHUNK):
            chunk = keys[start : start + _SQLITE_IN_CHUNK]
            placeholders = ",".join("?" for _ in chunk)
            for (found,) in self._db.execute(
                f'SELECT value FROM "{table}" WHERE value IN ({placeholders})',
                chunk,
            ):
                matches += counts[found]
        return matches

    def _numeric_index(self) -> tuple[bool, set[float] | str]:
        if self._num_cache is not None:
            return self._num_cache
        if self._values is not None:
            num_unique = not self._dup_numeric
            num_set: set[float] = set()
            for item in self._values:
                parsed = _finite_float(item)
                if parsed is None:
                    continue
                if parsed in num_set:
                    num_unique = False
                else:
                    num_set.add(parsed)
            self._num_cache = (num_unique, num_set)
            return self._num_cache
        self._flush()
        db, num_table = self._pool.next_table()
        num_unique = not self._dup_numeric
        cursor = db.execute(f'SELECT value FROM "{self._table}"')
        while rows := cursor.fetchmany(_SPILL_BATCH):
            nums = []
            for (item,) in rows:
                parsed = _finite_float(item)
                if parsed is not None:
                    nums.append((_sql_float_text(parsed),))
            if not nums:
                continue
            before = db.total_changes
            db.executemany(f'INSERT OR IGNORE INTO "{num_table}" VALUES (?)', nums)
            if db.total_changes - before != len(nums):
                num_unique = False
        self._num_cache = (num_unique, num_table)
        return self._num_cache

    def stats(self, numeric: bool, values: pd.Series) -> tuple[bool, float]:
        total = len(values)
        if not numeric:
            if self._values is not None:
                if not total:
                    return self.unique, 0.0
                counts = Counter(values.astype(str))
                matches = sum(cnt for val, cnt in counts.items() if val in self._values)
                return self.unique, matches / total
            self._flush()
            if not total:
                return self.unique, 0.0
            counts = Counter(values.astype(str))
            matches = self._sqlite_count_matches(self._table, counts)
            return self.unique, matches / total

        num_unique, num_store = self._numeric_index()
        if not total:
            return num_unique, 0.0
        if isinstance(num_store, set):
            counts = Counter(0.0 if float(v) == 0.0 else float(v) for v in values)
            matches = sum(cnt for val, cnt in counts.items() if val in num_store)
            return num_unique, matches / total
        counts = Counter(_sql_float_text(float(v)) for v in values)
        matches = self._sqlite_count_matches(num_store, counts)
        return num_unique, matches / total


def _column(path: Path, column: str, limit: int) -> pd.Series:
    suffix = path.suffix.lower()
    if suffix in (".csv", ".tsv"):
        with path.open("rb") as stream:
            sample = stream.read(65536)
        encoding = "utf-8-sig"
        delimiter = delimiter_of(sample.decode(encoding, errors="replace"), suffix)
        frame = pd.read_csv(
            path,
            encoding=encoding,
            sep=delimiter,
            usecols=lambda name: str(name).strip() == column,
            nrows=limit,
            keep_default_na=False,
            dtype=str,
        )
        cells = frame.iloc[:, 0].tolist()
        return _typed_column(cells, _column_format(cells))
    if suffix == ".xlsx":
        frame = pd.read_excel(
            path,
            usecols=lambda name: str(name).strip() == column,
            nrows=limit,
            dtype=object,
            engine="openpyxl",
        )
        return _numeric_objects(frame).iloc[:, 0]
    reader = pyreadstat.read_dta if suffix == ".dta" else pyreadstat.read_sav
    _, metadata = reader(str(path), metadataonly=True)
    original = next(name for name in metadata.column_names if name.strip() == column)
    frame, _ = reader(str(path), usecols=[original], row_limit=limit, user_missing=True)
    return _numeric_objects(frame).iloc[:, 0]


def _read_sample_frame(path: Path, resource, frequency: Counter, limit: int) -> pd.DataFrame:
    """Read up to ``limit`` rows of a table once and type each column within its sample budget."""
    length = min(resource.row_count, limit)
    suffix = path.suffix.lower()
    if suffix in (".csv", ".tsv"):
        with path.open("rb") as stream:
            sample = stream.read(65536)
        encoding = "utf-8-sig"
        delimiter = delimiter_of(sample.decode(encoding, errors="replace"), suffix)
        raw_frame = pd.read_csv(
            path,
            encoding=encoding,
            sep=delimiter,
            nrows=length,
            keep_default_na=False,
            dtype=str,
        )
        by_name = {str(name).strip(): name for name in raw_frame.columns}
        columns = {}
        for column in resource.column_names:
            wanted = length if frequency[column] > 1 else min(length, TYPE_SAMPLE_ROWS)
            cells = raw_frame[by_name[column]].tolist()[:wanted]
            columns[column] = _typed_column(cells, _column_format(cells)).reindex(range(length))
        return pd.DataFrame(columns)
    if suffix == ".xlsx":
        raw_frame = _numeric_objects(
            pd.read_excel(path, nrows=length, dtype=object, engine="openpyxl")
        )
    else:
        reader = pyreadstat.read_dta if suffix == ".dta" else pyreadstat.read_sav
        raw_frame, _ = reader(str(path), row_limit=length, user_missing=True)
        raw_frame = _numeric_objects(raw_frame)
    by_name = {str(name).strip(): name for name in raw_frame.columns}
    columns = {}
    for column in resource.column_names:
        wanted = length if frequency[column] > 1 else min(length, TYPE_SAMPLE_ROWS)
        columns[column] = raw_frame[by_name[column]].iloc[:wanted].reindex(range(length))
    return pd.DataFrame(columns)


def _key_chunks(path: Path, column: str):
    suffix = path.suffix.lower()
    if suffix in (".csv", ".tsv"):
        with path.open("rb") as stream:
            sample = stream.read(65536)
        delimiter = delimiter_of(sample.decode("utf-8-sig", errors="replace"), suffix)
        for chunk in pd.read_csv(
            path,
            encoding="utf-8-sig",
            sep=delimiter,
            usecols=lambda c: str(c).strip() == column,
            keep_default_na=False,
            dtype=str,
            chunksize=10000,
        ):
            yield chunk.iloc[:, 0].replace("", None)
    elif suffix == ".xlsx":
        workbook = load_workbook(path, read_only=True, data_only=True)
        try:
            rows = workbook.worksheets[0].iter_rows(values_only=True)
            header = next(rows)
            index = next(i for i, name in enumerate(header) if str(name).strip() == column)
            cells = []
            for row in rows:
                cells.append(row[index] if index < len(row) else None)
                if len(cells) == 10000:
                    yield pd.Series(cells)
                    cells = []
            if cells:
                yield pd.Series(cells)
        finally:
            workbook.close()
    else:
        reader = pyreadstat.read_dta if suffix == ".dta" else pyreadstat.read_sav
        _, metadata = reader(str(path), metadataonly=True)
        original = next(name for name in metadata.column_names if name.strip() == column)
        for offset in range(0, metadata.number_rows, 10000):
            frame, _ = reader(
                str(path), usecols=[original], row_offset=offset, row_limit=10000, user_missing=True
            )
            yield _numeric_objects(frame).iloc[:, 0]


def _append_non_tabular(result: dict, resources) -> dict:
    for resource in resources:
        if resource.row_count is None:
            result["resources"].append(
                {
                    "name": resource.name,
                    "role": "aside",
                    "key": None,
                    "via": None,
                    "cardinality": None,
                    "coverage": None,
                    "unique_on_lookup": None,
                    "confidence": "none",
                    "reason": "This file is not tabular.",
                }
            )
    return result


def suggest_prepared(
    resources,
    frames: dict[str, pd.DataFrame],
    key_indexes: dict[tuple[str, str], BoundedKeySet],
    *,
    sampled: bool,
    fallback_paths: dict[str, Path] | None = None,
    pool: KeyIndexPool | None = None,
) -> dict:
    """Detect relations from pre-sampled frames and pre-indexed key sets."""
    counts = {
        resource.name: resource.row_count
        for resource in resources
        if resource.row_count is not None
    }
    owned_pool = KeyIndexPool() if pool is None else None
    active_pool = owned_pool or pool

    def key_stats(name, column, numeric, values):
        identity = (name, column)
        index = key_indexes.get(identity)
        if index is None:
            if not fallback_paths or name not in fallback_paths:
                raise KeyError(f"Missing key index for {name}.{column}")
            index = BoundedKeySet(active_pool)
            for raw in _key_chunks(fallback_paths[name], column):
                index.add_series(raw)
            key_indexes[identity] = index
        return index.stats(numeric, values)

    try:
        result = detect_relations(
            frames,
            sampled=sampled,
            row_counts=counts,
            key_stats=key_stats,
        )
    finally:
        if owned_pool is not None:
            owned_pool.close()
    return _append_non_tabular(result, resources)


def suggest_files(files):
    """Detect from (resource, local path) pairs without loading full table bodies."""
    tables = [(resource, path) for resource, path in files if resource.row_count is not None]
    frequency = Counter(column for resource, _ in tables for column in resource.column_names)
    # The frames retain empty placeholders for non-key columns to check column clashes.
    # Account for those as well as the populated key columns in the memory budget.
    column_count = sum(len(resource.column_names) for resource, _ in tables)
    limit = max(1, MAX_KEY_CELLS // max(1, column_count))
    sampled = any(resource.row_count > limit for resource, _ in tables)
    frames = {
        resource.name: _read_sample_frame(path, resource, frequency, limit)
        for resource, path in tables
    }
    paths = {resource.name: path for resource, path in tables}
    with KeyIndexPool() as pool:
        return suggest_prepared(
            [resource for resource, _ in files],
            frames,
            {},
            sampled=sampled,
            fallback_paths=paths,
            pool=pool,
        )


async def suggest_resources(store, resources):
    with tempfile.TemporaryDirectory(prefix="logos-relations-") as directory:
        files = []
        for index, resource in enumerate(resources):
            if resource.row_count is None:
                files.append((resource, None))
                continue
            path = Path(directory) / f"{index}.{resource.format}"
            digest = hashlib.sha256()
            try:
                with path.open("wb") as output:
                    async for chunk in store.open(resource.storage_key):
                        digest.update(chunk)
                        output.write(chunk)
            except FileNotFoundError as exc:
                raise APIError(409, "PACKAGE_INTEGRITY_ERROR", "Resource is missing") from exc
            if digest.hexdigest() != resource.sha256:
                raise APIError(409, "PACKAGE_INTEGRITY_ERROR", "Resource checksum does not match")
            files.append((resource, path))
        return await run_in_threadpool(suggest_files, files)
