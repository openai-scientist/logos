"""The tables of dataset versions a data Workspace stands on, read by the Platform.

An intake's table is built again from its raw file; a published version's is its stored file.
Each is checked against the recorded ``output_sha256``. A Workspace never writes them: it reads
them, and keeps them only with the facts of the process, by hash."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any
from uuid import UUID

import pandas as pd
from fastapi.concurrency import run_in_threadpool
from logos_dataset.combine import CombineRefused, Part, combine
from logos_dataset.facts import FACTS, Facts
from logos_dataset.layers import frame_sha256
from logos_dataset.rebuild import table_bytes, table_from_bytes
from logos_dataset.seal import NotSealed, PartGate, SealBroken
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from management.core.errors import APIError
from management.datasets.intake import INTAKE_TABLE, IntakeBroken, load_intake, raw_bytes
from management.datasets.models import Dataset, DatasetVersion
from management.datasets.package import _read_frame, package_resources, resource_bytes
from management.infra.file_store import FileStore
from management.workspace.exposure import RECIPE
from management.workspace.models import StudyRecord
from management.workspace.opened import may_be_read, sealed_by

#: The file name a table is handed to the data core under: its extension picks the reader.
TABLE_NAME = "table.parquet"
TABLE_FACT = "dataset_table"
#: The roles of the files that make a research line's table with its primary one.
COMBINED = ("stack", "lookup")


@dataclass
class TableCache:
    """Tables by hash: a parent's table, or a revision's (its parent plus its steps), kept with
    the data core's other facts of this process (``logos_dataset.facts.FACTS``)."""

    facts: Facts = field(default_factory=lambda: FACTS)

    def get(self, key: str) -> bytes | None:
        return self.facts.get(TABLE_FACT, key)

    def put(self, key: str, table: bytes) -> None:
        self.facts.put(TABLE_FACT, key, table)


def cache_of(app_state) -> TableCache:
    cache = getattr(app_state, "dataset_tables", None)
    if cache is None:
        cache = app_state.dataset_tables = TableCache()
    return cache


class ParentUnreadable(RuntimeError):
    """The parent's table cannot be read as recorded; ``code`` names the integrity error."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


async def collection_table(
    db: AsyncSession, store: FileStore, version: DatasetVersion
) -> tuple[bytes, dict]:
    """Materialize the saved, integrity-checked resource configuration without writing it."""
    descriptor = version.descriptor
    if (
        version.layout != "package"
        or not isinstance(descriptor, dict)
        or not version.descriptor_key
    ):
        raise APIError(409, "PACKAGE_INTEGRITY_ERROR", "Package descriptor is missing")
    canonical = json.dumps(
        descriptor, sort_keys=True, ensure_ascii=False, separators=(",", ":")
    ).encode()
    try:
        stored = await raw_bytes(store, version.descriptor_key)
    except FileNotFoundError as error:
        raise APIError(409, "PACKAGE_INTEGRITY_ERROR", "Package descriptor is missing") from error
    if hashlib.sha256(canonical).hexdigest() != version.package_sha256 or stored != canonical:
        raise APIError(409, "PACKAGE_INTEGRITY_ERROR", "Package descriptor checksum does not match")
    resources = await package_resources(db, version.id)
    entries = descriptor.get("resources")
    if (
        not isinstance(entries, list)
        or len(entries) != len(resources)
        or any(
            not isinstance(entry, dict)
            or any(
                entry.get(key) != value
                for key, value in {
                    "name": resource.name,
                    "path": resource.path,
                    "sha256": resource.sha256,
                    "md5": resource.md5,
                    "format": resource.format,
                    "logos:role": resource.role,
                    "logos:key": resource.key,
                }.items()
            )
            for entry, resource in zip(entries, resources, strict=True)
        )
        or [r.position for r in resources] != list(range(len(resources)))
    ):
        raise APIError(409, "PACKAGE_INTEGRITY_ERROR", "Package resources do not match descriptor")
    primary = [r for r in resources if r.role == "primary"]
    if len(primary) != 1 or descriptor.get("logos:combination_confirmed") is False:
        raise APIError(
            422, "PACKAGE_NO_TABLE", "A configured package needs exactly one primary resource"
        )
    active = [r for r in resources if r.role in ("primary", "stack", "lookup")]
    if any(r.row_count is None for r in active) or any(
        r.role not in ("primary", "stack", "lookup", "aside") for r in resources
    ):
        raise APIError(422, "PACKAGE_NO_TABLE", "Combined resources must be readable tables")
    contents = {r.name: await resource_bytes(store, r) for r in active}

    def make() -> tuple[bytes, dict]:
        frames = {r.name: _read_frame(contents[r.name], r) for r in active}
        parts = [
            Part(r.role, r.name, frames[r.name], key=r.key) for r in active if r.role != "primary"
        ]
        frame, report = combine(frames[primary[0].name], primary[0].name, parts)
        return table_bytes(frame), report

    try:
        return await run_in_threadpool(make)
    except CombineRefused as error:
        raise APIError(
            422, "PACKAGE_COMBINE_REFUSED", str(error), reason=error.reason, detail=error.details
        ) from error
    except (ValueError, OSError) as error:
        raise APIError(422, "PACKAGE_NO_TABLE", "A package resource cannot be read") from error


async def _published_copy(
    db: AsyncSession, store: FileStore, intake: DatasetVersion
) -> bytes | None:
    """The stored file of a version of the same dataset published with the very table of
    ``intake`` (no step changed it), checked by hash; None when there is none."""
    copies = await db.scalars(
        select(DatasetVersion)
        .where(
            DatasetVersion.dataset_id == intake.dataset_id,
            DatasetVersion.kind == "published",
            DatasetVersion.layout == "file",
            DatasetVersion.output_sha256 == intake.output_sha256,
            DatasetVersion.storage_key.is_not(None),
        )
        .order_by(DatasetVersion.created_at)
    )
    for copy in copies:
        if not await store.exists(copy.storage_key):
            continue
        table = await raw_bytes(store, copy.storage_key)
        same = await run_in_threadpool(lambda t=table: frame_sha256(table_from_bytes(t)))
        if same == intake.output_sha256:
            return table
    return None


async def parent_table(db: AsyncSession, store: FileStore, version: DatasetVersion | None) -> bytes:
    """The table of an intake (built again from its raw file) or of a published version (its
    stored file), checked against the recorded ``output_sha256``. An intake the core reads
    otherwise today than when it was recorded is taken from the version published with it."""
    if version is None:
        raise ParentUnreadable("parent_unreadable", "the version opened from no longer exists")
    if version.layout == "package":
        try:
            return (await collection_table(db, store, version))[0]
        except APIError as error:
            raise ParentUnreadable("parent_unreadable", str(error)) from error
    if version.kind == "intake":
        raw = await db.get(DatasetVersion, version.parent_version_id)
        if raw is None or raw.storage_key is None or not await store.exists(raw.storage_key):
            if (kept := await _published_copy(db, store, version)) is not None:
                return kept
            raise ParentUnreadable("parent_unreadable", "the raw file of the Intake cannot be read")
        try:
            return await run_in_threadpool((await load_intake(store, raw, version)).table_bytes)
        except IntakeBroken as error:
            if (kept := await _published_copy(db, store, version)) is not None:
                return kept
            raise ParentUnreadable("intake_not_reconstructing", str(error)) from error
    if version.kind == "published":
        if version.storage_key is None or not await store.exists(version.storage_key):
            raise ParentUnreadable("parent_unreadable", "the parent's table cannot be read")
        table = await raw_bytes(store, version.storage_key)
        same = await run_in_threadpool(lambda: frame_sha256(table_from_bytes(table)))
        if same != version.output_sha256:
            raise ParentUnreadable(
                "parent_unreadable", "the parent's table is not the one recorded"
            )
        return table
    raise ParentUnreadable("parent_unreadable", "a raw file is no parent of a revision")


async def exploration_rows(
    store: FileStore, version: DatasetVersion, contract: Mapping[str, Any], frame: pd.DataFrame
) -> pd.DataFrame:
    """The rows of a published version its seal leaves open, every row without one. A seal whose
    part cannot be told is a refusal, never every row."""
    if sealed_by(version, contract) is None:
        return frame
    part = (version.source_details or {}).get("seal_part")
    try:
        raw = await raw_bytes(store, part["storage_key"]) if part else b""
    except FileNotFoundError:
        raw = b""
    except Exception as error:  # noqa: BLE001 - each store fails its own way
        raise ParentUnreadable(
            "publication_store", "The file that says which rows are kept aside cannot be read now: "
            "try again",
        ) from error  # fmt: skip
    if part and hashlib.sha256(raw).hexdigest() == part["sha256"]:
        try:
            mask = (await run_in_threadpool(table_from_bytes, raw))["confirmation"].to_numpy()
            return PartGate(frame, mask, part).exploration()
        except (NotSealed, SealBroken, ValueError, KeyError):
            pass
    raise ParentUnreadable(
        "publication_seal",
        "Which rows of this version are kept aside cannot be told: publish the data again, or seal "
        "its intake in a new Data Workspace",
    )


async def rows_now(
    db: AsyncSession, store: FileStore, project_id: UUID, version: DatasetVersion,
    contract: Mapping[str, Any], frame: pd.DataFrame,
) -> pd.DataFrame:  # fmt: skip
    """The rows of a published version anybody may read now: ``frame`` itself without a seal, or
    once the rows kept aside ``may_be_read``."""
    part = (version.source_details or {}).get("seal_part")
    if part and await may_be_read(db, project_id, str(part["seal_id"])):
        return frame
    return await exploration_rows(store, version, contract, frame)


async def cached_parent(app_state, db: AsyncSession, version: DatasetVersion | None) -> bytes:
    """The parent's table, from the cache by hash when it is there."""
    if version is None:
        return await parent_table(db, app_state.file_store, version)
    cache = cache_of(app_state)
    digest = version.package_sha256 if version.layout == "package" else version.output_sha256
    key = f"{version.id}:{digest}"
    table = cache.get(key)
    if table is None and version.kind == "intake":
        table = cache.facts.get(INTAKE_TABLE, version.output_sha256)
    if table is None:
        table = await parent_table(db, app_state.file_store, version)
        cache.put(key, table)
    return table


# ---- the table of a research line made of several files -----------------------------------------


def label_of(dataset: Dataset | None, version: DatasetVersion) -> str:
    """How rows from ``version`` are named in the table (``combine.SOURCE_COLUMN``)."""
    name = dataset.name if dataset is not None else "dataset"
    return f"{name} {version.kind} v{version.version_number}"


async def _read(app_state, db: AsyncSession, version, fresh: bool) -> bytes:
    if fresh:
        return await parent_table(db, app_state.file_store, version)
    return await cached_parent(app_state, db, version)


async def line_parts(
    app_state, db: AsyncSession, inputs: list[dict[str, Any]], *, fresh: bool = False
) -> list[Part]:
    """The files besides the primary table, read and checked against their recorded hashes."""
    parts: list[Part] = []
    for spec in inputs:
        if spec.get("role") not in COMBINED:
            continue
        version = await db.get(DatasetVersion, UUID(str(spec["version_id"])))
        if version is not None and spec.get("output_sha256") not in (None, version.output_sha256):
            raise ParentUnreadable(
                "input_changed", f"{spec.get('label')} is not the version the line declared"
            )
        table = await _read(app_state, db, version, fresh)
        parts.append(
            Part(spec["role"], str(spec.get("label") or version.id),
                 await run_in_threadpool(table_from_bytes, table), key=spec.get("key"))
        )  # fmt: skip
    return parts


async def line_table(
    app_state,
    db: AsyncSession,
    primary: DatasetVersion | None,
    inputs: list[dict[str, Any]],
    *,
    fresh: bool = False,
) -> bytes:
    """The table a research line studies: the primary version's, with the files its ``inputs``
    stack under it and join to it (``logos_dataset.combine``). With no such file, the primary
    table itself. ``fresh``: every file read again, none from the cache (publishing)."""
    combined = [s for s in inputs if s.get("role") in COMBINED]
    if not combined:
        return await _read(app_state, db, primary, fresh)
    key = "line:" + hashlib.sha256(
        json.dumps([str(primary.id) if primary else None, primary.output_sha256 if primary
                    else None, combined], sort_keys=True, default=str).encode()
    ).hexdigest()  # fmt: skip
    cache = cache_of(app_state)
    if not fresh and (found := cache.get(key)) is not None:
        return found
    try:
        made, _ = await _combined(app_state, db, primary, combined, fresh)
    except CombineRefused as error:
        raise ParentUnreadable("inputs_do_not_combine", str(error)) from error
    cache.put(key, made)
    return made


async def _combined(
    app_state, db: AsyncSession, primary: DatasetVersion | None, combined: list[dict], fresh: bool
) -> tuple[bytes, dict[str, Any]]:
    table = await _read(app_state, db, primary, fresh)
    parts = await line_parts(app_state, db, combined, fresh=fresh)
    dataset = await db.get(Dataset, primary.dataset_id)

    def make() -> tuple[bytes, dict[str, Any]]:
        frame, report = combine(table_from_bytes(table), label_of(dataset, primary), parts)
        return table_bytes(frame), report

    return await run_in_threadpool(make)


async def measure_line(
    app_state, db: AsyncSession, primary: DatasetVersion, inputs: list[dict[str, Any]]
) -> dict[str, Any]:
    """What the files would make, before anything is opened on them: the rows each stacked
    file adds, the rows each lookup finds and misses, the columns it brings, the columns of the
    table. Raises ``CombineRefused`` (with its rule) when they cannot make one table."""
    _, report = await _combined(app_state, db, primary, inputs, False)
    return report


async def inputs_of(db: AsyncSession, workspace_id: UUID) -> tuple[str | None, list[dict]]:
    """The version a data Workspace was opened from and the files its line declares, as its
    latest revision holds them (none before it is opened)."""
    row = await db.scalar(
        select(StudyRecord)
        .where(StudyRecord.workspace_id == workspace_id, StudyRecord.object_kind == RECIPE)
        .order_by(StudyRecord.seq.desc())
        .limit(1)
    )
    if row is None:
        return None, []
    data = (row.payload or {}).get("data") or {}
    return data.get("opened_from_version_id"), list(data.get("inputs") or [])


async def workspace_table(
    app_state, db: AsyncSession, workspace_id: UUID, version: DatasetVersion | None
) -> bytes:
    """The table a data Workspace reads for ``version``: the line's table when ``version`` is
    the one it was opened from, else the version's own."""
    opened, inputs = await inputs_of(db, workspace_id)
    if version is not None and opened == str(version.id):
        return await line_table(app_state, db, version, inputs)
    return await cached_parent(app_state, db, version)
