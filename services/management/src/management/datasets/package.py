"""Validation, single-pass inspection, and combine summaries for dataset packages."""

import csv
import hashlib
import io
import json
import math
import re
import tempfile
import zipfile
from collections import Counter
from dataclasses import dataclass
from itertools import chain
from pathlib import Path, PurePosixPath
from types import SimpleNamespace
from typing import Any
from uuid import uuid4

import pandas as pd
from fastapi import UploadFile
from fastapi.concurrency import run_in_threadpool
from logos_dataset.combine import SOURCE_COLUMN, CombineRefused, Part, _keys, _numeric_key, _stack
from logos_dataset.layers import _column_format, _typed_column, read_file
from pandas.api import types as pandas_types
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from management.connections.connectors.base import ConnectorError
from management.connections.connectors.google_drive import open_workbook
from management.core.errors import APIError
from management.datasets import relations as package_relations
from management.datasets.csv_inspection import (
    _END_OF_FILE,
    CsvSummary,
    InvalidCsv,
    _records,
    check_header,
)
from management.datasets.dataset_ingest import (
    StoredCsv,
    _add_version,
    _commit,
    _discard,
    _locked_writable_project,
    ensure_file_type_allowed,
)
from management.datasets.models import DatasetVersion, DatasetVersionResource
from management.datasets.preview import _cell
from management.datasets.relations import (
    TYPE_SAMPLE_ROWS,
    BoundedKeySet,
    KeyIndexPool,
    _read_sample_frame,
    relations_cache_envelope,
    suggest_prepared,
)
from management.datasets.table_inspection import (
    DATA_TYPES,
    MAX_ZIP_MEMBER_BYTES,
    MAX_ZIP_MEMBERS,
    ZIP_SIZE_FACTOR,
    _is_junk,
    _unsafe_name,
    extension_of,
    inspect_by_extension,
    text_delimiter,
)
from management.infra.file_store import StoredFile
from management.projects.project_status import refresh_project_status

_INTEGER_RE = re.compile(r"-?(0|[1-9]\d*)")
_INT64_DIGITS = 18
_EXACT_FLOAT_INT_DIGITS = 15


async def package_resources(db: AsyncSession, version_id):
    return list(
        await db.scalars(
            select(DatasetVersionResource)
            .where(DatasetVersionResource.version_id == version_id)
            .order_by(DatasetVersionResource.position)
        )
    )


def resource_item(resource):
    return {
        "name": resource.name,
        "path": resource.path,
        "format": resource.format,
        "mediatype": resource.mediatype,
        "bytes": resource.bytes,
        "sha256": resource.sha256,
        "md5": resource.md5,
        "row_count": resource.row_count,
        "column_names": resource.column_names,
        "schema": resource.schema_,
        "role": resource.role,
        "key": resource.key,
        "position": resource.position,
    }


def synchronize_relations(descriptor, resources):
    """Write each lookup as a foreign key on the preceding resource providing its key."""
    entries = {entry["name"]: entry for entry in descriptor["resources"]}
    primary = next(resource for resource in resources if resource.role == "primary")
    names = {resource.name for resource in resources}
    schemas = {}
    for resource in resources:
        schema = dict(entries[resource.name].get("schema") or {})
        foreign = [
            fk
            for fk in schema.get("foreignKeys", [])
            if fk.get("reference", {}).get("resource") not in names
        ]
        if foreign:
            schema["foreignKeys"] = foreign
        else:
            schema.pop("foreignKeys", None)
        schemas[resource.name] = schema
    providers = [primary] + [r for r in resources if r.role == "stack"]
    for resource in resources:
        if resource.role != "lookup" or not resource.key:
            continue
        provider = next((r for r in providers if resource.key in (r.column_names or [])), primary)
        schemas[provider.name].setdefault("foreignKeys", []).append(
            {
                "fields": resource.key,
                "reference": {"resource": resource.name, "fields": resource.key},
            }
        )
        providers.append(resource)
    for resource in resources:
        if entries[resource.name].get("schema") is not None or schemas[resource.name]:
            resource.schema_ = schemas[resource.name]
            entries[resource.name]["schema"] = schemas[resource.name]


async def resource_bytes(store, resource):
    try:
        content = b"".join([chunk async for chunk in store.open(resource.storage_key)])
    except FileNotFoundError as exc:
        raise APIError(409, "PACKAGE_INTEGRITY_ERROR", "Resource is missing") from exc
    if hashlib.sha256(content).hexdigest() != resource.sha256:
        raise APIError(409, "PACKAGE_INTEGRITY_ERROR", "Resource checksum does not match")
    return content


def _read_frame(content: bytes, resource) -> pd.DataFrame:
    with tempfile.TemporaryDirectory(prefix="logos-package-") as directory:
        path = Path(directory) / ("table." + resource.format)
        path.write_bytes(content)
        return read_file(path, header=True).frame


def _read_key_columns(
    content: bytes,
    resource,
    wanted: list[str],
    delimiter: str | None = None,
) -> dict[str, pd.Series]:
    """Read only the columns needed for lookup join evaluation."""
    if not wanted:
        return {}
    wanted_set = set(wanted)
    fmt = (resource.format or "").lower()
    if fmt in ("csv", "tsv"):
        sep = delimiter or text_delimiter(io.BytesIO(content), f".{fmt}")
        frame = pd.read_csv(
            io.BytesIO(content),
            encoding="utf-8-sig",
            sep=sep,
            usecols=lambda col: str(col).strip() in wanted_set,
            keep_default_na=False,
            dtype=str,
        )
        by_name = {str(col).strip(): col for col in frame.columns}
        result: dict[str, pd.Series] = {}
        for col in wanted:
            raw = frame[by_name[col]]
            result[col] = raw.mask(raw == "", pd.NA).astype("string")
        return result
    frame = _read_frame(content, resource)
    return {col: frame[col] for col in wanted}


def combine_report_from_bytes(
    resources,
    contents_by_name: dict[str, bytes],
    delimiters: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Compute the exact combine summary or refusal without materializing unused columns."""
    primary = next(resource for resource in resources if resource.role == "primary")
    active = [resource for resource in resources if resource.role in ("primary", "stack", "lookup")]
    non_primary = [resource for resource in active if resource is not primary]
    stacks = [resource for resource in non_primary if resource.role == "stack"]
    lookups = [resource for resource in non_primary if resource.role == "lookup"]

    primary_cols = [str(c) for c in (primary.column_names or [])]
    if not non_primary:
        return {
            "status": "ok",
            "primary": {"label": primary.name, "rows": primary.row_count},
            "parts": [],
            "rows": primary.row_count,
            "columns": primary_cols,
        }

    delims = delimiters or {}
    needed_keys = {resource.key for resource in lookups if resource.key}
    part_reports: dict[str, dict[str, Any]] = {}

    try:
        if stacks:
            if SOURCE_COLUMN in primary_cols:
                raise CombineRefused(
                    "source_column_taken",
                    f"the table already has a column {SOURCE_COLUMN}: "
                    "rename it before stacking files",
                )
            for stack_res in stacks:
                theirs = [str(c) for c in (stack_res.column_names or [])]
                missing = [c for c in primary_cols if c not in theirs]
                extra = [c for c in theirs if c not in primary_cols]
                if missing or extra:
                    raise CombineRefused(
                        "stack_columns_differ",
                        f"{stack_res.name} has other columns than the primary table "
                        f"(missing: {', '.join(missing) or 'none'}; "
                        f"extra: {', '.join(extra) or 'none'})",
                        missing=missing,
                        extra=extra,
                    )
            primary_frame = _read_frame(contents_by_name[primary.name], primary)
            stack_parts = [
                Part(
                    "stack",
                    stack_res.name,
                    _read_frame(contents_by_name[stack_res.name], stack_res),
                )
                for stack_res in stacks
            ]
            stacked = _stack(primary_frame.reset_index(drop=True), primary.name, stack_parts)
            for part in stack_parts:
                part_reports[part.label] = part.report
            current_column_names = [str(c) for c in stacked.columns]
            total_rows = len(stacked)
            current_cols = {
                col: stacked[col] for col in current_column_names if col in needed_keys
            }
        else:
            current_column_names = list(primary_cols)
            total_rows = primary.row_count
            primary_needed = [col for col in primary_cols if col in needed_keys]
            current_cols = _read_key_columns(
                contents_by_name[primary.name],
                primary,
                primary_needed,
                delims.get(primary.name),
            )

        for idx, lookup_res in enumerate(lookups):
            key = lookup_res.key
            part_col_names = [str(c) for c in (lookup_res.column_names or [])]
            if not key or key not in current_column_names or key not in part_col_names:
                raise CombineRefused(
                    "lookup_key_missing",
                    f"the key {key!r} must be a column of the table and of {lookup_res.name}",
                    key=key,
                )
            brought = [col for col in part_col_names if col != key]
            clash = [col for col in brought if col in current_column_names]
            if clash:
                raise CombineRefused(
                    "column_clash",
                    f"{lookup_res.name} brings columns the table already has: {', '.join(clash)}",
                    columns=clash,
                )
            later_keys = {other.key for other in lookups[idx + 1 :] if other.key}
            part_needed = [col for col in part_col_names if col == key or col in later_keys]
            part_cols = _read_key_columns(
                contents_by_name[lookup_res.name],
                lookup_res,
                part_needed,
                delims.get(lookup_res.name),
            )
            numeric = _numeric_key(current_cols[key], part_cols[key])
            theirs = _keys(part_cols[key], numeric)
            theirs_valid = theirs.dropna()
            repeated = int(theirs_valid.duplicated().sum())
            if repeated:
                raise CombineRefused(
                    "lookup_key_not_unique",
                    f"{repeated} key values of {lookup_res.name} name more than one row: "
                    "joining would copy rows of the table",
                    repeated=repeated,
                )
            ours = _keys(current_cols[key], numeric)
            valid_keys = set(theirs_valid.tolist())
            matched = sum(1 for value in ours.dropna().tolist() if value in valid_keys)
            if any(col in later_keys for col in brought):
                mask = theirs.notna()
                valid_index = theirs[mask].to_numpy()
                for col in brought:
                    if col in later_keys:
                        mapping = pd.Series(part_cols[col][mask].to_numpy(), index=valid_index)
                        current_cols[col] = ours.map(mapping)
            current_column_names.extend(brought)
            part_reports[lookup_res.name] = {
                "role": "lookup",
                "label": lookup_res.name,
                "key": key,
                "rows": lookup_res.row_count,
                "matched_rows": matched,
                "unmatched_rows": int(total_rows - matched),
                "columns_added": brought,
            }

        return {
            "status": "ok",
            "primary": {"label": primary.name, "rows": primary.row_count},
            "parts": [part_reports[resource.name] for resource in non_primary],
            "rows": total_rows,
            "columns": current_column_names,
        }
    except CombineRefused as exc:
        return {
            "status": "refused",
            "reason": exc.reason,
            "message": str(exc),
            "details": exc.details,
        }


async def combine_report(store, resources):
    active = [resource for resource in resources if resource.role in ("primary", "stack", "lookup")]
    contents = {resource.name: await resource_bytes(store, resource) for resource in active}
    return await run_in_threadpool(combine_report_from_bytes, resources, contents)


async def descriptor_write(store, prefix, descriptor):
    canonical = json.dumps(
        descriptor, sort_keys=True, ensure_ascii=False, separators=(",", ":")
    ).encode()
    digest = hashlib.sha256(canonical).hexdigest()
    key = f"{prefix}/descriptors/{digest}.json"

    async def chunks():
        yield canonical

    try:
        await store.put(key, chunks())
    except FileExistsError:
        existing = b"".join([chunk async for chunk in store.open(key)])
        if hashlib.sha256(existing).hexdigest() != digest:
            raise APIError(
                409, "PACKAGE_INTEGRITY_ERROR", "Descriptor checksum does not match"
            ) from None
    return key, digest, len(canonical)


@dataclass
class PackageFile:
    path: str
    name: str
    content: bytes
    summary: CsvSummary | None
    declaration: dict[str, Any]
    inferred_schema: dict[str, Any] | None = None
    sample_frame: pd.DataFrame | None = None
    delimiter: str | None = None


def _slug(path: str) -> str:
    stem = PurePosixPath(path).stem.lower()
    return re.sub(r"[^a-z0-9]+", "-", stem).strip("-") or "resource"


def _schema(declaration: dict, summary: CsvSummary | None) -> dict | None:
    source = declaration.get("schema")
    if not isinstance(source, dict):
        return (
            {"fields": [{"name": name, "type": "string"} for name in summary.column_names]}
            if summary
            else None
        )
    fields = source.get("fields", [])
    if not isinstance(fields, list) or any(not isinstance(field, dict) for field in fields):
        raise APIError(422, "INVALID_DATASET", "The resource schema is invalid")
    result = {
        "fields": [
            {key: field[key] for key in ("name", "type", "format") if key in field}
            for field in fields
        ]
    }
    for key in ("primaryKey", "foreignKeys"):
        if key in source:
            result[key] = source[key]
    relations = result.get("foreignKeys", [])
    if not isinstance(relations, list) or any(
        not isinstance(relation, dict)
        or not isinstance(relation.get("reference"), dict)
        or not isinstance(relation["reference"].get("resource", ""), str)
        or not (
            isinstance(relation.get("fields"), str)
            or (
                isinstance(relation.get("fields"), list)
                and all(isinstance(field, str) for field in relation["fields"])
            )
        )
        for relation in relations
    ):
        raise APIError(422, "INVALID_DATASET", "The resource foreign keys are invalid")
    return result


def _inferred_schema(item: PackageFile) -> dict:
    if item.inferred_schema is not None:
        return item.inferred_schema
    with tempfile.TemporaryDirectory(prefix="logos-package-schema-") as directory:
        path = Path(directory) / f"table{extension_of(item.path)}"
        path.write_bytes(item.content)
        frame = read_file(path, header=True).frame
    fields = []
    for name in frame.columns:
        dtype = frame[name].dtype
        kind = (
            "boolean"
            if pandas_types.is_bool_dtype(dtype)
            else "integer"
            if pandas_types.is_integer_dtype(dtype)
            else "number"
            if pandas_types.is_numeric_dtype(dtype)
            else "datetime"
            if pandas_types.is_datetime64_any_dtype(dtype)
            else "string"
        )
        fields.append({"name": str(name), "type": kind})
    return {"fields": fields}


def _scan_csv_header(content: bytes, extension: str) -> tuple[str, list[str]]:
    handle = io.BytesIO(content)
    delimiter = text_delimiter(handle, extension)
    handle.seek(0)
    text = io.TextIOWrapper(handle, encoding="utf-8-sig", newline="")
    try:
        first = next(_records(text, delimiter), None)
        if first is None:
            raise InvalidCsv("The file is empty")
        return delimiter, check_header(first[1])
    except UnicodeDecodeError as exc:
        raise InvalidCsv("The file must be UTF-8 encoded text") from exc
    except csv.Error as exc:
        raise InvalidCsv(f"The file is not valid CSV: {exc}") from exc
    finally:
        text.detach()


def _scan_csv_single_pass(
    content: bytes,
    delimiter: str,
    columns: list[str],
    shared_cols: set[str],
    sample_limit: int,
    pool: KeyIndexPool,
    resource_name: str,
    key_indexes: dict[tuple[str, str], BoundedKeySet],
) -> tuple[CsvSummary, dict[str, Any], pd.DataFrame]:
    """Validate a CSV and gather row count, column types, sample, and key sets in one pass."""
    ncols = len(columns)
    has_nonempty = [False] * ncols
    can_int = [True] * ncols
    can_float = [True] * ncols
    can_float_plain = [True] * ncols
    active_type_cols = list(range(ncols))

    sample_limits = [
        sample_limit if columns[j] in shared_cols else min(sample_limit, TYPE_SAMPLE_ROWS)
        for j in range(ncols)
    ]
    sample_cells: list[list[str]] = [[] for _ in range(ncols)]
    col_indexes: list[BoundedKeySet | None] = [
        BoundedKeySet(pool) if columns[j] in shared_cols else None for j in range(ncols)
    ]
    shared_indices = [j for j in range(ncols) if col_indexes[j] is not None]

    handle = io.BytesIO(content)
    text = io.TextIOWrapper(handle, encoding="utf-8-sig", newline="")
    rows = 0
    _float = float
    _isfinite = math.isfinite
    _repr = repr
    _int_match = _INTEGER_RE.fullmatch
    _eof = _END_OF_FILE
    _eof_row = [_END_OF_FILE]
    try:
        reader = csv.reader(chain(text, _eof_row), delimiter=delimiter)
        header_row = next(reader, None)
        if header_row is None or header_row == _eof_row:
            raise InvalidCsv("The file is empty")
        if header_row and header_row[-1].endswith(_eof):
            raise InvalidCsv(
                "Line 1 opens a quote that is never closed, so the lines after it would "
                "be read as one cell. Close or remove the quote on that line, then upload the "
                "file again"
            )
        start = reader.line_num + 1
        for row in reader:
            if row == _eof_row:
                break
            if row and row[-1].endswith(_eof):
                raise InvalidCsv(
                    f"Line {start} opens a quote that is never closed, so the lines after it would "
                    "be read as one cell. Close or remove the quote on that line, then upload the "
                    "file again"
                )
            if not row:
                start = reader.line_num + 1
                continue
            if len(row) != ncols:
                raise InvalidCsv(
                    f"Line {start} has {len(row)} values but the header has {ncols} columns"
                )
            if rows < sample_limit:
                for j in range(ncols):
                    if rows < sample_limits[j]:
                        sample_cells[j].append(row[j])
            if shared_indices:
                for j in shared_indices:
                    cell = row[j]
                    if cell:
                        col_indexes[j].add(cell)
            if active_type_cols:
                dropped = False
                for j in active_type_cols:
                    cell = row[j]
                    if not cell:
                        continue
                    has_nonempty[j] = True
                    if can_int[j]:
                        digits = len(cell) - (cell[0] == "-")
                        if (
                            cell != "-0"
                            and digits <= _INT64_DIGITS
                            and _int_match(cell) is not None
                        ):
                            can_float[j] = False
                            if can_float_plain[j] and digits > _EXACT_FLOAT_INT_DIGITS:
                                n = _float(cell)
                                if not (n.is_integer() and str(int(n)) == cell):
                                    can_float_plain[j] = False
                            continue
                        can_int[j] = False
                    if can_float[j] or can_float_plain[j]:
                        try:
                            n = _float(cell)
                        except ValueError:
                            can_float[j] = False
                            can_float_plain[j] = False
                        else:
                            if not _isfinite(n):
                                can_float[j] = False
                                can_float_plain[j] = False
                            else:
                                r = _repr(n)
                                if r == cell:
                                    if (
                                        can_float_plain[j]
                                        and (r.endswith(".0") or "e" in r or "E" in r)
                                        and n.is_integer()
                                    ):
                                        can_float_plain[j] = False
                                else:
                                    can_float[j] = False
                                    if can_float_plain[j] and not (
                                        n.is_integer() and str(int(n)) == cell
                                    ):
                                        can_float_plain[j] = False
                    if not (can_int[j] or can_float[j] or can_float_plain[j]):
                        dropped = True
                if dropped:
                    active_type_cols = [
                        j
                        for j in active_type_cols
                        if can_int[j] or can_float[j] or can_float_plain[j]
                    ]
            rows += 1
            start = reader.line_num + 1
        if rows == 0:
            raise InvalidCsv("The file has a header row but no data rows")
    except UnicodeDecodeError as exc:
        raise InvalidCsv("The file must be UTF-8 encoded text") from exc
    except csv.Error as exc:
        raise InvalidCsv(f"The file is not valid CSV: {exc}") from exc
    finally:
        text.detach()

    for j in shared_indices:
        key_indexes[(resource_name, columns[j])] = col_indexes[j]

    fields = []
    for j, name in enumerate(columns):
        if not has_nonempty[j]:
            kind = "string"
        elif can_int[j]:
            kind = "integer"
        elif can_float[j] or can_float_plain[j]:
            kind = "number"
        else:
            kind = "string"
        fields.append({"name": name, "type": kind})

    length = min(rows, sample_limit)
    sample_frame = pd.DataFrame(
        {
            columns[j]: _typed_column(sample_cells[j], _column_format(sample_cells[j])).reindex(
                range(length)
            )
            for j in range(ncols)
        }
    )
    return CsvSummary(row_count=rows, column_names=columns), {"fields": fields}, sample_frame


def _workbook_summary(content: bytes) -> CsvSummary:
    try:
        book = open_workbook(io.BytesIO(content), len(content))
        try:
            sheet = book.worksheets[0]
            rows = sheet.iter_rows(values_only=True)
            columns = check_header([str(value or "") for value in next(rows)])
            count = sum(1 for row in rows if any(value is not None for value in row))
            if not count:
                raise InvalidCsv("The first sheet has no data rows")
            return CsvSummary(row_count=count, column_names=columns)
        finally:
            book.close()
    except (
        ConnectorError,
        IndexError,
        StopIteration,
        zipfile.BadZipFile,
        ValueError,
        KeyError,
    ) as exc:
        raise InvalidCsv("The file is not a readable workbook") from exc


def workbook_rows(content: bytes, limit: int):
    book = open_workbook(io.BytesIO(content), len(content))
    try:
        rows = book.worksheets[0].iter_rows(values_only=True)
        columns = [str(value or "").strip() for value in next(rows)]
        result = []
        for row in rows:
            if any(value is not None for value in row):
                result.append([_cell(value) for value in row[: len(columns)]])
                if len(result) == limit:
                    break
        return columns, result
    finally:
        book.close()


def _archive(content: bytes, limit: int) -> dict[str, bytes]:
    try:
        with zipfile.ZipFile(io.BytesIO(content)) as archive:
            members = archive.infolist()
            if len(members) > MAX_ZIP_MEMBERS:
                raise InvalidCsv("The zip file has too many members")
            if any(m.flag_bits & 1 or _unsafe_name(m.filename) for m in members):
                raise InvalidCsv("The zip file has an encrypted or unsafe member")
            if sum(m.file_size for m in members) > min(limit * ZIP_SIZE_FACTOR, 1_048_576_000):
                raise InvalidCsv("The zip file is too large once unpacked")
            result = {}
            for member in members:
                if member.is_dir() or _is_junk(member.filename):
                    continue
                if member.file_size > MAX_ZIP_MEMBER_BYTES:
                    raise APIError(413, "DATASET_TOO_LARGE", "A zip member is too large")
                path = member.filename.replace("\\", "/")
                if path in result:
                    raise InvalidCsv("The zip has duplicate paths")
                with archive.open(member) as stream:
                    data = stream.read(MAX_ZIP_MEMBER_BYTES + 1)
                if len(data) > MAX_ZIP_MEMBER_BYTES:
                    raise APIError(413, "DATASET_TOO_LARGE", "A zip member is too large")
                result[path] = data
            return result
    except (zipfile.BadZipFile, RuntimeError, NotImplementedError, EOFError) as exc:
        raise InvalidCsv("The zip file cannot be read") from exc


def _parse_package_prepared(
    files: list[tuple[str, bytes]],
    limit: int,
    pool: KeyIndexPool | None = None,
) -> tuple[dict, list[PackageFile], dict[tuple[str, str], BoundedKeySet], Counter, int]:
    """Read a zip or group of files, doing a single scan per CSV when a key pool is supplied."""
    try:
        if len(files) == 1 and extension_of(files[0][0]) == ".zip":
            contents = _archive(files[0][1], limit)
        else:
            if len(files) > MAX_ZIP_MEMBERS or any(_unsafe_name(name) for name, _ in files):
                raise InvalidCsv("The package has too many files or an unsafe path")
            contents = dict(files)
            if len(contents) != len(files):
                raise InvalidCsv("The package has duplicate paths")
        descriptor_names = [
            n for n in ("datapackage.json", "dataset-metadata.json") if n in contents
        ]
        if len(descriptor_names) > 1:
            raise InvalidCsv("The package has two descriptors")
        descriptor = json.loads(contents.pop(descriptor_names[0])) if descriptor_names else {}
        if len(contents) >= MAX_ZIP_MEMBERS:
            raise InvalidCsv("The package has too many resources for a Data Package archive")
        if not isinstance(descriptor, dict) or not isinstance(
            descriptor.get("resources", []), list
        ):
            raise InvalidCsv("The package descriptor is invalid")
        declared = {}
        for item in descriptor.get("resources", []):
            if not isinstance(item, dict) or not isinstance(item.get("path"), str):
                raise InvalidCsv("Every declared resource needs a local path")
            path = item["path"]
            if _unsafe_name(path) or path not in contents or path in declared:
                raise InvalidCsv("A declared resource path is missing, unsafe or duplicated")
            declared[path] = item

        entries = []
        names = set()
        csv_headers: dict[str, tuple[str, list[str]]] = {}
        other_summaries: dict[str, CsvSummary | None] = {}
        for path, content in contents.items():
            declaration = declared.get(path, {})
            name = declaration.get("name") or _slug(path)
            if (
                not isinstance(name, str)
                or len(name) > 200
                or not re.fullmatch(r"[a-z0-9][a-z0-9._-]*", name)
            ):
                raise InvalidCsv("A resource name is not a slug")
            if name in names:
                raise APIError(422, "RESOURCE_NAME_TAKEN", "Resource names must be unique")
            names.add(name)
            extension = extension_of(path)
            if pool is not None and extension in (".csv", ".tsv"):
                csv_headers[path] = _scan_csv_header(content, extension)
            elif extension == ".xlsx":
                other_summaries[path] = _workbook_summary(content)
            elif extension in DATA_TYPES:
                other_summaries[path] = inspect_by_extension(io.BytesIO(content), extension)
            else:
                other_summaries[path] = None
            entries.append((path, name, content, declaration, extension))

        all_table_columns = [
            *(cols for _, cols in csv_headers.values()),
            *(summary.column_names for summary in other_summaries.values() if summary is not None),
        ]
        frequency = Counter(col for cols in all_table_columns for col in cols)
        column_count = sum(len(cols) for cols in all_table_columns)
        sample_limit = max(1, package_relations.MAX_KEY_CELLS // max(1, column_count))
        shared_cols = {col for col, count in frequency.items() if count > 1}

        key_indexes: dict[tuple[str, str], BoundedKeySet] = {}
        result: list[PackageFile] = []
        for path, name, content, declaration, _extension in entries:
            if path in csv_headers:
                delimiter, cols = csv_headers[path]
                summary, inferred, sample_frame = _scan_csv_single_pass(
                    content,
                    delimiter,
                    cols,
                    shared_cols,
                    sample_limit,
                    pool,
                    name,
                    key_indexes,
                )
                result.append(
                    PackageFile(
                        path,
                        name,
                        content,
                        summary,
                        declaration,
                        inferred_schema=inferred,
                        sample_frame=sample_frame,
                        delimiter=delimiter,
                    )
                )
            else:
                result.append(
                    PackageFile(path, name, content, other_summaries[path], declaration)
                )

        if not any(item.summary for item in result):
            raise APIError(422, "PACKAGE_NO_TABLE", "The package needs a readable table")
        return descriptor, result, key_indexes, frequency, sample_limit
    except (InvalidCsv, json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise APIError(422, "INVALID_DATASET", str(exc)) from exc


def parse_package(files: list[tuple[str, bytes]], limit: int) -> tuple[dict, list[PackageFile]]:
    """Read a zip or a group of files, checking all paths before looking at their contents."""
    descriptor, result, _, _, _ = _parse_package_prepared(files, limit, pool=None)
    return descriptor, result


def _suggest_upload_prepared(
    files: list[PackageFile],
    key_indexes: dict[tuple[str, str], BoundedKeySet],
    frequency: Counter,
    sample_limit: int,
    pool: KeyIndexPool,
) -> dict:
    resources_meta = [
        SimpleNamespace(
            name=item.name,
            row_count=item.summary.row_count if item.summary else None,
            column_names=item.summary.column_names if item.summary else None,
        )
        for item in files
    ]
    sampled = any(item.summary.row_count > sample_limit for item in files if item.summary)
    frames: dict[str, pd.DataFrame] = {}
    need_disk = [item for item in files if item.summary and item.sample_frame is None]
    for item in files:
        if item.summary and item.sample_frame is not None:
            frames[item.name] = item.sample_frame

    if not need_disk:
        return suggest_prepared(
            resources_meta,
            frames,
            key_indexes,
            sampled=sampled,
            pool=pool,
        )

    with tempfile.TemporaryDirectory(prefix="logos-relations-upload-") as directory:
        fallback_paths: dict[str, Path] = {}
        for index, item in enumerate(need_disk):
            path = Path(directory) / f"{index}{extension_of(item.path)}"
            path.write_bytes(item.content)
            fallback_paths[item.name] = path
            meta = SimpleNamespace(
                name=item.name,
                row_count=item.summary.row_count,
                column_names=item.summary.column_names,
            )
            frames[item.name] = _read_sample_frame(path, meta, frequency, sample_limit)
        return suggest_prepared(
            resources_meta,
            frames,
            key_indexes,
            sampled=sampled,
            fallback_paths=fallback_paths,
            pool=pool,
        )


def _prepare_upload(inputs: list[tuple[str, bytes]], limit: int):
    """Unzip, single-pass validate/infer/sample/index, and detect relations once."""
    with KeyIndexPool() as pool:
        metadata, files, key_indexes, frequency, sample_limit = _parse_package_prepared(
            inputs, limit, pool=pool
        )
        suggestion = _suggest_upload_prepared(files, key_indexes, frequency, sample_limit, pool)
    return metadata, files, suggestion


async def upload_package(
    db: AsyncSession,
    store,
    project_id,
    dataset_id,
    principal,
    uploads: list[UploadFile],
    limit: int,
    request_id,
):
    if not uploads:
        raise APIError(422, "PACKAGE_NO_TABLE", "The package needs files")
    inputs = []
    size = 0
    for upload in uploads:
        content = await upload.read(limit + 1)
        size += len(content)
        if size > limit:
            raise APIError(413, "DATASET_TOO_LARGE", "The package is too large")
        inputs.append((upload.filename or "", content))
    metadata, files, suggestion = await run_in_threadpool(_prepare_upload, inputs, limit)
    tables = [item for item in files if item.summary]
    has_declarations = any("logos:role" in item.declaration for item in files) or any(
        isinstance(item.declaration.get("schema"), dict)
        and bool(item.declaration["schema"].get("foreignKeys"))
        for item in files
    )
    if not has_declarations:
        by_name = {item.name: item for item in files}
        files = [by_name[entry["name"]] for entry in suggestion["resources"]]
        for entry in suggestion["resources"]:
            item = by_name[entry["name"]]
            role = entry["role"]
            if role == "stack" and suggestion["sampled"]:
                role = "aside"
            item.declaration["logos:role"] = role
            if role == "lookup":
                item.declaration["logos:key"] = entry["key"]
        tables = [item for item in files if item.summary]
    # Table Schema foreign keys point from the main table to its lookup resources.
    targets = {
        relation.get("reference", {}).get("resource")
        for item in tables
        if isinstance(item.declaration.get("schema"), dict)
        and isinstance(item.declaration["schema"].get("foreignKeys", []), list)
        for relation in item.declaration["schema"].get("foreignKeys", [])
        if isinstance(relation, dict) and isinstance(relation.get("reference"), dict)
    }
    for item in tables:
        declared_schema = item.declaration.get("schema")
        if not isinstance(declared_schema, dict):
            continue
        relations = declared_schema.get("foreignKeys", [])
        if not isinstance(relations, list):
            raise APIError(422, "INVALID_DATASET", "The resource foreign keys are invalid")
        for relation in relations:
            if not isinstance(relation, dict) or not isinstance(relation.get("reference"), dict):
                continue
            reference = relation["reference"]
            target = next(
                (other for other in tables if other.name == reference.get("resource")), None
            )
            if target is not None and target is not item:
                if item.name not in targets:
                    item.declaration.setdefault("logos:role", "primary")
                target.declaration.setdefault("logos:role", "lookup")
                if isinstance(reference.get("fields"), str):
                    target.declaration.setdefault("logos:key", reference["fields"])
    explicit = [item for item in files if item.declaration.get("logos:role") == "primary"]
    if len(explicit) > 1:
        raise APIError(422, "PACKAGE_TWO_PRIMARY", "A package has one primary resource")
    eligible = [item for item in tables if "logos:role" not in item.declaration]
    if not explicit and not eligible:
        raise APIError(422, "PACKAGE_NO_TABLE", "The package needs a primary table")
    primary = explicit[0] if explicit else max(eligible, key=lambda item: len(item.content))
    if primary.summary is None:
        raise APIError(422, "PACKAGE_NO_TABLE", "The primary resource must be a table")
    version_id = uuid4()
    prefix = f"projects/{project_id}/datasets/{dataset_id}/{version_id}"
    resources = []
    for position, item in enumerate(files):
        ext = extension_of(item.path)
        if len(ext) > 32 or (ext and not re.fullmatch(r"\.[a-z0-9]+", ext)):
            raise APIError(422, "INVALID_DATASET", "Resource file extension is invalid")
        role = item.declaration.get("logos:role", "primary" if item is primary else "aside")
        if role not in ("primary", "stack", "lookup", "aside") or (
            role != "aside" and not item.summary
        ):
            raise APIError(422, "INVALID_DATASET", "Invalid resource role")
        declared_key = item.declaration.get("logos:key")
        mediatype = item.declaration.get("mediatype")
        if (
            declared_key is not None
            and (not isinstance(declared_key, str) or len(declared_key) > 255)
        ) or (mediatype is not None and (not isinstance(mediatype, str) or len(mediatype) > 255)):
            raise APIError(422, "INVALID_DATASET", "Invalid resource key or media type")
        sha256 = hashlib.sha256(item.content).hexdigest()
        schema = (
            item.inferred_schema
            if item.summary
            and "schema" not in item.declaration
            and item.inferred_schema is not None
            else await run_in_threadpool(_inferred_schema, item)
            if item.summary and "schema" not in item.declaration
            else _schema(item.declaration, item.summary)
        )
        resource = DatasetVersionResource(
            version_id=version_id,
            name=item.name,
            path=f"resources/{item.name}{ext}",
            storage_key=f"{prefix}/resources/{item.name}{ext}",
            format=ext.lstrip("."),
            mediatype=mediatype,
            bytes=len(item.content),
            sha256=sha256,
            md5=hashlib.md5(item.content, usedforsecurity=False).hexdigest(),
            row_count=item.summary.row_count if item.summary else None,
            column_names=item.summary.column_names if item.summary else None,
            schema_=schema,
            role=role,
            key=declared_key,
            position=position,
        )
        resources.append(resource)
    primary_resource = next(resource for resource in resources if resource.role == "primary")
    primary_schema = primary_resource.schema_ or {}
    for relation in primary_schema.get("foreignKeys", []):
        if not isinstance(relation, dict) or not isinstance(relation.get("reference"), dict):
            continue
        reference = relation["reference"]
        target = next(
            (resource for resource in resources if resource.name == reference.get("resource")), None
        )
        fields = reference.get("fields")
        if (
            target is not None
            and target.role == "lookup"
            and target.key is None
            and isinstance(fields, str)
        ):
            target.key = fields
    descriptor = {
        k: metadata[k]
        for k in (
            "name",
            "title",
            "description",
            "version",
            "licenses",
            "contributors",
            "keywords",
            "sources",
            "homepage",
            "doi",
            "logos:relations",
        )
        if k in metadata
    }
    descriptor["resources"] = [
        dict(
            name=r.name,
            path=r.path,
            format=r.format,
            mediatype=r.mediatype,
            bytes=r.bytes,
            sha256=r.sha256,
            md5=r.md5,
            schema=r.schema_,
            **{k: item.declaration[k] for k in ("title", "description") if k in item.declaration},
            **{"logos:role": r.role, "logos:key": r.key},
        )
        for item, r in zip(files, resources, strict=True)
    ]
    synchronize_relations(descriptor, resources)
    contents_by_name = {item.name: item.content for item in files}
    delimiters_by_name = {item.name: item.delimiter for item in files if item.delimiter}
    combine_summary = await run_in_threadpool(
        combine_report_from_bytes, resources, contents_by_name, delimiters_by_name
    )
    relation_cache = relations_cache_envelope(version_id, resources, suggestion)

    canonical = json.dumps(
        descriptor, sort_keys=True, ensure_ascii=False, separators=(",", ":")
    ).encode()
    digest = hashlib.sha256(canonical).hexdigest()
    key = f"{prefix}/descriptors/{digest}.json"
    csv_entry = StoredCsv(
        version_id, key, "datapackage.json", primary.summary, StoredFile(len(canonical), digest)
    )
    stored = []
    try:
        project, settings = await _locked_writable_project(db, principal, project_id, csv_entry)
        for item in tables:
            ensure_file_type_allowed(settings, DATA_TYPES[extension_of(item.path)])
        for item, resource in zip(files, resources, strict=True):

            async def chunks(payload: bytes = item.content):
                yield payload

            await store.put(resource.storage_key, chunks())
            stored.append(resource.storage_key)

        async def descriptor_chunks():
            yield canonical

        await store.put(key, descriptor_chunks())
        stored.append(key)
        version = await _add_version(
            db,
            project_id=project_id,
            user_id=principal.user.id,
            dataset_id=dataset_id,
            csv=csv_entry,
            request_id=request_id,
        )
        version.layout = "package"
        version.descriptor = descriptor
        version.descriptor_key = key
        version.package_sha256 = digest
        version.combine_summary = combine_summary
        version.relation_suggestions = relation_cache
        db.add_all(resources)
        await refresh_project_status(db, project)
        await _commit(db, store, csv_entry)
        return version, resources, suggestion, combine_summary
    except BaseException:
        # If commit's answer was lost, keep the resources whenever the record exists or its
        # existence cannot be established; removing them would corrupt a committed version.
        try:
            await db.rollback()
            recorded = await db.scalar(
                select(DatasetVersion.id).where(DatasetVersion.id == version_id)
            )
        except Exception:
            recorded = version_id
        if recorded is None:
            for path in stored:
                await _discard(store, path)
        raise
