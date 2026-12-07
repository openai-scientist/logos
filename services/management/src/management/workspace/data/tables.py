"""The tables of dataset versions a data Workspace stands on, read by the Platform.

An intake's table is built again from its raw file; a published version's is its stored file.
Each is checked against the recorded ``output_sha256``. A Workspace never writes them: it reads
them, and keeps them only in a small cache by hash."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field

from fastapi.concurrency import run_in_threadpool
from logos_data.layers import frame_sha256
from logos_data.rebuild import table_from_bytes
from sqlalchemy.ext.asyncio import AsyncSession

from management.datasets.intake import IntakeBroken, load_intake
from management.datasets.models import DatasetVersion
from management.infra.file_store import FileStore

#: The file name a table is handed to the data core under: its extension picks the reader.
TABLE_NAME = "table.parquet"
_CACHE_ENTRIES = 8


@dataclass
class TableCache:
    """Tables by hash: a parent's table, or a revision's (its parent plus its steps)."""

    entries: OrderedDict[str, bytes] = field(default_factory=OrderedDict)

    def get(self, key: str) -> bytes | None:
        found = self.entries.get(key)
        if found is not None:
            self.entries.move_to_end(key)
        return found

    def put(self, key: str, table: bytes) -> None:
        self.entries[key] = table
        self.entries.move_to_end(key)
        while len(self.entries) > _CACHE_ENTRIES:
            self.entries.popitem(last=False)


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


async def cached_parent(app_state, db: AsyncSession, version: DatasetVersion | None) -> bytes:
    """The parent's table, from the cache by hash when it is there."""
    if version is None:
        return await parent_table(db, app_state.file_store, version)
    cache = cache_of(app_state)
    key = f"{version.id}:{version.output_sha256}"
    table = cache.get(key)
    if table is None:
        table = await parent_table(db, app_state.file_store, version)
        cache.put(key, table)
    return table
