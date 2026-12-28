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

from management.datasets.intake import INTAKE_TABLE, IntakeBroken, load_intake
from management.datasets.models import Dataset, DatasetVersion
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


async def _file(store: FileStore, key: str) -> bytes:
    return b"".join([chunk async for chunk in store.open(key)])


async def parent_table(db: AsyncSession, store: FileStore, version: DatasetVersion | None) -> bytes:
    """The table of an intake (built again from its raw file) or of a published version (its
    stored file), checked against the recorded ``output_sha256``."""
    if version is None:
        raise ParentUnreadable("parent_unreadable", "the version opened from no longer exists")
    if version.kind == "intake":
        raw = await db.get(DatasetVersion, version.parent_version_id)
        if raw is None or raw.storage_key is None or not await store.exists(raw.storage_key):
            raise ParentUnreadable("parent_unreadable", "the raw file of the Intake cannot be read")
        try:
            return (await load_intake(store, raw, version)).table_bytes()
        except IntakeBroken as error:
            raise ParentUnreadable("intake_not_reconstructing", str(error)) from error
    if version.kind == "published":
        if version.storage_key is None or not await store.exists(version.storage_key):
            raise ParentUnreadable("parent_unreadable", "the parent's table cannot be read")
        table = await _file(store, version.storage_key)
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
        raw = await _file(store, part["storage_key"]) if part else b""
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
    key = f"{version.id}:{version.output_sha256}"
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
