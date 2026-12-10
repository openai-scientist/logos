"""Read bounded columns for package relation suggestions."""

import hashlib
import sqlite3
import tempfile
from collections import Counter
from pathlib import Path

import pandas as pd
import pyreadstat
from fastapi.concurrency import run_in_threadpool
from logos_dataset.combine import _keys
from logos_dataset.layers import _column_format, _delimiter, _numeric_objects, _typed_column
from logos_dataset.relations import detect_relations
from openpyxl import load_workbook

from management.core.errors import APIError

# Bound retained key cells across the whole package; larger tables use a prefix sample.
MAX_KEY_CELLS = 1_000_000
TYPE_SAMPLE_ROWS = 100


def _column(path: Path, column: str, limit: int) -> pd.Series:
    suffix = path.suffix.lower()
    if suffix in (".csv", ".tsv"):
        with path.open("rb") as stream:
            sample = stream.read(65536)
        encoding = "utf-8-sig"
        delimiter = _delimiter(sample.decode(encoding, errors="replace"), suffix)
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


def _key_chunks(path: Path, column: str):
    suffix = path.suffix.lower()
    if suffix in (".csv", ".tsv"):
        with path.open("rb") as stream:
            sample = stream.read(65536)
        delimiter = _delimiter(sample.decode("utf-8-sig", errors="replace"), suffix)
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


def suggest_files(files):
    """Detect from (resource, local path) pairs without loading full table bodies."""
    tables = [(resource, path) for resource, path in files if resource.row_count is not None]
    frequency = Counter(column for resource, _ in tables for column in resource.column_names)
    # The frames retain empty placeholders for non-key columns to check column clashes.
    # Account for those as well as the populated key columns in the memory budget.
    column_count = sum(len(resource.column_names) for resource, _ in tables)
    limit = max(1, MAX_KEY_CELLS // max(1, column_count))
    sampled = any(resource.row_count > limit for resource, _ in tables)
    frames = {}
    counts = {}
    for resource, path in tables:
        length = min(resource.row_count, limit)
        columns = {}
        for column in resource.column_names:
            wanted = length if frequency[column] > 1 else min(length, TYPE_SAMPLE_ROWS)
            columns[column] = _column(path, column, wanted).reindex(range(length))
        frames[resource.name] = pd.DataFrame(columns)
        counts[resource.name] = resource.row_count
    paths = {resource.name: path for resource, path in tables}
    # Keys are scanned in chunks into a disk-backed index. This proves lookup
    # uniqueness and compares the sample against every lookup key, without retaining
    # the complete column in memory.
    with tempfile.TemporaryDirectory(prefix="logos-relation-keys-") as directory:
        db = sqlite3.connect(str(Path(directory) / "keys.sqlite"))
        indexes = {}

        def key_stats(name, column, numeric, values):
            identity = (name, column, numeric)
            if identity not in indexes:
                table = f"keys_{len(indexes)}"
                db.execute(f'CREATE TABLE "{table}" (value TEXT PRIMARY KEY) WITHOUT ROWID')
                unique = True
                for raw in _key_chunks(paths[name], column):
                    keys = _keys(raw, numeric).dropna().astype(str)
                    before = db.total_changes
                    db.executemany(
                        f'INSERT OR IGNORE INTO "{table}" VALUES (?)', ((value,) for value in keys)
                    )
                    if db.total_changes - before != len(keys):
                        unique = False
                indexes[identity] = (table, unique)
            table, unique = indexes[identity]
            matches = sum(
                db.execute(f'SELECT 1 FROM "{table}" WHERE value = ?', (str(value),)).fetchone()
                is not None
                for value in values
            )
            return unique, matches / len(values) if len(values) else 0.0

        try:
            result = detect_relations(
                frames,
                sampled=sampled,
                row_counts=counts,
                key_stats=key_stats,
            )
        finally:
            db.close()
    for resource, _ in files:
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
