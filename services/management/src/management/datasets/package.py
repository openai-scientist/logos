"""Validation of the files supplied for a dataset package."""

import hashlib
import io
import json
import re
import tempfile
import zipfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from types import SimpleNamespace
from typing import Any
from uuid import uuid4

from fastapi import UploadFile
from fastapi.concurrency import run_in_threadpool
from logos_dataset.combine import CombineRefused, Part, combine
from logos_dataset.layers import read_file
from pandas.api import types as pandas_types
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from management.connections.connectors.base import ConnectorError
from management.connections.connectors.google_drive import open_workbook
from management.core.errors import APIError
from management.datasets.csv_inspection import CsvSummary, InvalidCsv, check_header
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
from management.datasets.relations import suggest_files
from management.datasets.table_inspection import (
    DATA_TYPES,
    MAX_ZIP_MEMBER_BYTES,
    MAX_ZIP_MEMBERS,
    ZIP_SIZE_FACTOR,
    _is_junk,
    _unsafe_name,
    extension_of,
    inspect_by_extension,
)
from management.infra.file_store import StoredFile
from management.projects.project_status import refresh_project_status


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


def _suggest_upload(files):
    with tempfile.TemporaryDirectory(prefix="logos-relations-upload-") as directory:
        paths = []
        for index, item in enumerate(files):
            path = Path(directory) / f"{index}{extension_of(item.path)}"
            path.write_bytes(item.content)
            resource = SimpleNamespace(
                name=item.name,
                row_count=item.summary.row_count if item.summary else None,
                column_names=item.summary.column_names if item.summary else None,
            )
            paths.append((resource, path))
        return suggest_files(paths)


async def resource_bytes(store, resource):
    try:
        content = b"".join([chunk async for chunk in store.open(resource.storage_key)])
    except FileNotFoundError as exc:
        raise APIError(409, "PACKAGE_INTEGRITY_ERROR", "Resource is missing") from exc
    if hashlib.sha256(content).hexdigest() != resource.sha256:
        raise APIError(409, "PACKAGE_INTEGRITY_ERROR", "Resource checksum does not match")
    return content


def _read_frame(content, resource):
    with tempfile.TemporaryDirectory(prefix="logos-package-") as directory:
        path = Path(directory) / ("table." + resource.format)
        path.write_bytes(content)
        return read_file(path, header=True).frame


async def combine_report(store, resources):
    primary = next(resource for resource in resources if resource.role == "primary")
    active = [resource for resource in resources if resource.role in ("primary", "stack", "lookup")]
    frames = {}
    for resource in active:
        content = await resource_bytes(store, resource)
        frames[resource.name] = await run_in_threadpool(_read_frame, content, resource)
    parts = [
        Part(resource.role, resource.name, frames[resource.name], resource.key)
        for resource in active
        if resource is not primary
    ]
    try:
        _, report = await run_in_threadpool(combine, frames[primary.name], primary.name, parts)
        return {"status": "ok", **report}
    except CombineRefused as exc:
        return {
            "status": "refused",
            "reason": exc.reason,
            "message": str(exc),
            "details": exc.details,
        }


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
            if sum(m.file_size for m in members) > limit * ZIP_SIZE_FACTOR:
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


def parse_package(files: list[tuple[str, bytes]], limit: int) -> tuple[dict, list[PackageFile]]:
    """Read a zip or a group of files, checking all paths before looking at their contents."""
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
        result = []
        names = set()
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
            summary = None
            if extension == ".xlsx":
                summary = _workbook_summary(content)
            elif extension in DATA_TYPES:
                summary = inspect_by_extension(io.BytesIO(content), extension)
            result.append(PackageFile(path, name, content, summary, declaration))
        if not any(item.summary for item in result):
            raise APIError(422, "PACKAGE_NO_TABLE", "The package needs a readable table")
        return descriptor, result
    except (InvalidCsv, json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise APIError(422, "INVALID_DATASET", str(exc)) from exc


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
    metadata, files = parse_package(inputs, limit)
    tables = [item for item in files if item.summary]
    has_declarations = any("logos:role" in item.declaration for item in files) or any(
        isinstance(item.declaration.get("schema"), dict)
        and bool(item.declaration["schema"].get("foreignKeys"))
        for item in files
    )
    if not has_declarations:
        suggestion = await run_in_threadpool(_suggest_upload, files)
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
            await run_in_threadpool(_inferred_schema, item)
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
    canonical = json.dumps(
        descriptor, sort_keys=True, ensure_ascii=False, separators=(",", ":")
    ).encode()
    digest = hashlib.sha256(canonical).hexdigest()
    key = f"{prefix}/descriptors/{digest}.json"
    csv = StoredCsv(
        version_id, key, "datapackage.json", primary.summary, StoredFile(len(canonical), digest)
    )
    stored = []
    try:
        project, settings = await _locked_writable_project(db, principal, project_id, csv)
        for item in tables:
            ensure_file_type_allowed(settings, DATA_TYPES[extension_of(item.path)])
        for item, resource in zip(files, resources, strict=True):

            async def chunks():
                yield item.content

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
            csv=csv,
            request_id=request_id,
        )
        version.layout = "package"
        version.descriptor = descriptor
        version.descriptor_key = key
        version.package_sha256 = digest
        db.add_all(resources)
        await refresh_project_status(db, project)
        await _commit(db, store, csv)
        return version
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
