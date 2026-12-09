"""The Intake of a raw file, built when the file is received.

The Dataset core types the raw file (``logos_dataset.intake``): each column gets an inferred type, a
cell its column cannot type keeps its text in the exception ledger, a declared missing code keeps
its value. The Intake is recorded only when its typed table and ledger give back every cell of the
raw file. Its table is not stored as a file: it is a function of the raw bytes, so reading it builds
it again from the raw file and checks the result against the recorded ``output_sha256`` (a mismatch
is an integrity error). A raw file of the same bytes as one the project already took reuses that
file's Intake instead of typing it again.

A local file (kept on a runner) and a zip file get no Intake: the Platform does not read their data.
"""

import logging
from dataclasses import dataclass
from functools import partial
from pathlib import PurePosixPath
from typing import Any
from uuid import UUID, uuid4

from fastapi.concurrency import run_in_threadpool
from logos_data.params import SUITE_VERSION
from logos_dataset.intake import Intake, build_intake
from logos_dataset.layers import environment
from logos_dataset.rebuild import identity_sha256, recipe_sha256
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import aliased

from management.datasets.models import Dataset, DatasetVersion
from management.datasets.table_inspection import ZIP_DATA_EXTENSIONS
from management.infra.file_store import FileStore

logger = logging.getLogger("management.datasets")

#: The recipe of every Intake: the data core's typing of the raw file.
INTAKE_RECIPE = [{"kind": "intake", "by": "logos_dataset.intake.build_intake"}]
#: File types whose data the Platform reads into an Intake.
INTAKE_EXTENSIONS = ZIP_DATA_EXTENSIONS


class IntakeBroken(RuntimeError):
    """The raw file cannot be read, or its Intake built again is not the one recorded."""


@dataclass(frozen=True, slots=True)
class IntakeResult:
    """What an Intake records about itself; never a cell of data."""

    output_sha256: str
    row_count: int
    column_names: list[str]
    details: dict[str, Any]


def _file_name(storage_key: str) -> str:
    """The name the data core reads the raw file by: its extension picks the reader."""
    return PurePosixPath(storage_key).name


def _details(intake: Intake, raw_sha256: str) -> dict[str, Any]:
    env = environment()
    return {
        # the raw file is the parent: its bytes' hash stands for its output
        "identity_sha256": identity_sha256(
            raw_sha256, recipe_sha256(INTAKE_RECIPE), SUITE_VERSION, env
        ),
        "environment": env,
        "reader": intake.reader,
        "types": intake.types,
        "unreadable_cells": len(intake.exceptions),
        "unreadable_by_column": {
            name: sum(1 for e in intake.exceptions if e["column"] == name)
            for name in intake.types
            if any(e["column"] == name for e in intake.exceptions)
        },
        "coded_missing": intake.coded_missing,
    }


#: The Platform takes only CSV files whose first row names the columns (``inspect_csv``): every
#: Intake reads that row as the header, and is built again the same way.
HEADER = True


def _build(data: bytes, file_name: str, raw_sha256: str) -> IntakeResult:
    intake = build_intake(data, file_name, header=HEADER)
    columns = [str(c) for c in intake.frame.columns]
    return IntakeResult(
        intake.output_sha256, len(intake.frame), columns, _details(intake, raw_sha256)
    )


async def raw_bytes(store: FileStore, key: str) -> bytes:
    return b"".join([chunk async for chunk in store.open(key)])


async def _reusable(db: AsyncSession, project_id: UUID, sha256: str) -> DatasetVersion | None:
    """An Intake the project already holds for a raw file of these bytes."""
    raw = aliased(DatasetVersion)
    return await db.scalar(
        select(DatasetVersion)
        .join(raw, raw.id == DatasetVersion.parent_version_id)
        .join(Dataset, Dataset.id == raw.dataset_id)
        .where(
            DatasetVersion.kind == "intake",
            raw.sha256 == sha256,
            Dataset.project_id == project_id,
        )
        .order_by(DatasetVersion.created_at)
        .limit(1)
    )


async def prepare_intake(
    db: AsyncSession,
    store: FileStore,
    project_id: UUID,
    storage_key: str | None,
    sha256: str,
) -> IntakeResult | None:
    """The Intake of a stored raw file, or None when there is none: the file is local or a zip,
    or the core cannot give back every cell of it (logged by kind, never by content)."""
    if storage_key is None or PurePosixPath(storage_key).suffix.lower() not in INTAKE_EXTENSIONS:
        return None
    earlier = await _reusable(db, project_id, sha256)
    if earlier is not None and earlier.output_sha256:
        details = {**(earlier.source_details or {}), "reused_from": str(earlier.id)}
        return IntakeResult(earlier.output_sha256, earlier.row_count, earlier.column_names, details)
    data = await raw_bytes(store, storage_key)
    try:
        return await run_in_threadpool(_build, data, _file_name(storage_key), sha256)
    except Exception as error:  # the message may quote a cell: only its kind is logged
        logger.warning("no intake for a received file: %s", type(error).__name__)
        return None


def intake_version(raw: DatasetVersion, result: IntakeResult, user_id: UUID) -> DatasetVersion:
    """The Intake's version: numbered as its raw file, its parent the raw file, no stored file."""
    return DatasetVersion(
        id=uuid4(),
        dataset_id=raw.dataset_id,
        version_number=raw.version_number,
        kind="intake",
        parent_version_id=raw.id,
        storage="platform",
        storage_key=None,
        disclosure="standard",
        original_filename=raw.original_filename,
        size_bytes=0,
        # No file of its own: the hash that names its data is the table's.
        sha256=result.output_sha256,
        content_sha256=None,
        row_count=result.row_count,
        column_names=result.column_names,
        source_type=raw.source_type,
        source_details=result.details,
        recipe_sha256=recipe_sha256(INTAKE_RECIPE),
        output_sha256=result.output_sha256,
        checks_version=SUITE_VERSION,
        status="active",
        created_by_user_id=user_id,
    )


async def load_intake(store: FileStore, raw: DatasetVersion, intake: DatasetVersion) -> Intake:
    """The Intake built again from its raw file; ``IntakeBroken`` when the raw file cannot be read
    or the result is not the Intake recorded (it no longer gives back the raw file)."""
    if raw.storage_key is None or not await store.exists(raw.storage_key):
        raise IntakeBroken("the raw file of this Intake cannot be read")
    data = await raw_bytes(store, raw.storage_key)
    try:
        built = await run_in_threadpool(
            partial(build_intake, header=HEADER), data, _file_name(raw.storage_key)
        )
    except Exception as error:
        raise IntakeBroken("the Intake no longer gives back its raw file") from error
    if built.output_sha256 != intake.output_sha256:
        raise IntakeBroken("the Intake built again is not the one recorded")
    return built
