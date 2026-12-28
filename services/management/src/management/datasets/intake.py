"""The Intake of an original file, built when the file is received.

The Dataset core types the original file (``logos_dataset.intake``): each column gets an
inferred type, a cell its column cannot type keeps its text in the exception ledger, a declared
missing code keeps its value. The Intake is recorded only when its typed table and ledger give back
every cell of the original file. Its table is not stored as a file: it is a function of the
original bytes, so reading it builds it again from the original file and checks the result against
the recorded ``output_sha256`` (a mismatch is an integrity error). An original file of the same
bytes as one the project already took reuses that file's Intake instead of typing it again.

A workbook gets one Intake per sheet the core reads as a table, each naming its sheet; none is
joined to another, and which one is the study's table is the researcher's and the agent's call.
A zip file gets no Intake: the Platform does not read its data.
"""

import asyncio
import logging
from collections import Counter
from dataclasses import dataclass, field
from functools import partial
from pathlib import PurePosixPath
from typing import Any
from uuid import UUID, uuid4

import pandas as pd
from logos_data.masks import MISSING_TOKENS
from logos_data.params import SUITE_VERSION, Params
from logos_dataset.facts import FACTS
from logos_dataset.intake import Intake, build_intake
from logos_dataset.layers import environment, sheet_names
from logos_dataset.rebuild import identity_sha256, recipe_sha256
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import aliased

from management.core.heavy import heavy_turn, run_heavy
from management.datasets.models import Dataset, DatasetVersion
from management.datasets.preview import PERSONAL_SCAN_ROWS, personal_values
from management.datasets.table_inspection import ZIP_DATA_EXTENSIONS
from management.infra.file_store import FileStore

logger = logging.getLogger("management.datasets")

#: The recipe of every Intake: the data core's typing of the original file.
INTAKE_RECIPE = [{"kind": "intake", "by": "logos_dataset.intake.build_intake"}]
#: The table of an Intake just built, among the facts of the process (``FACTS``), by its hash.
INTAKE_TABLE = "intake_table"
#: File types whose data the Platform reads into an Intake: a workbook, kept whole as uploaded,
#: is read sheet by sheet.
INTAKE_EXTENSIONS = (*ZIP_DATA_EXTENSIONS, ".xlsx")


class IntakeBroken(RuntimeError):
    """The original file cannot be read, or its Intake built again is not the one recorded."""


@dataclass(frozen=True, slots=True)
class IntakeResult:
    """What an Intake records about itself; never a cell of data."""

    output_sha256: str
    row_count: int
    column_names: list[str]
    details: dict[str, Any]
    #: the sheet of the workbook it is the table of; "" for any other file
    sheet: str = ""
    #: its columns with a value that reads as personal in the first rows (an email, a phone)
    personal_values: list[str] = field(default_factory=list)


def _file_name(storage_key: str) -> str:
    """The name the data core reads the original file by: its extension picks the reader."""
    return PurePosixPath(storage_key).name


def _details(intake: Intake, raw_sha256: str) -> dict[str, Any]:
    env = environment()
    empty = [e for e in intake.exceptions if not e.get("value_kept")]
    # a missing value as files write it ("NaN", "N/A") is a missing value: nothing was lost, so
    # no check calls its column mixed; the ledger keeps its text all the same
    lost = [e for e in empty if e["text"].strip() not in MISSING_TOKENS]
    return {
        # the original file is the parent: its bytes' hash stands for its output
        "identity_sha256": identity_sha256(
            raw_sha256, recipe_sha256(INTAKE_RECIPE), SUITE_VERSION, env
        ),
        "environment": env,
        "reader": intake.reader,
        "types": intake.types,
        "unreadable_cells": len(lost),
        "unreadable_by_column": {
            name: sum(1 for e in lost if e["column"] == name)
            for name in intake.types
            if any(e["column"] == name for e in lost)
        },
        # the texts lost on enough rows to be named, with their rows
        "unreadable_texts": {
            name: named
            for name in intake.types
            if (
                named := {
                    t: n
                    for t, n in Counter(
                        e["text"].strip() for e in lost if e["column"] == name
                    ).items()
                    if n >= Params().min_cell
                }
            )
        },
        # numbers written another way: read as numbers, their text kept in the ledger
        "rewritten_cells": len(intake.exceptions) - len(empty),
        "decimal_comma_columns": [
            name
            for name in intake.types
            if any(
                e["column"] == name and e.get("value_kept") and "," in e["text"]
                for e in intake.exceptions
            )
        ],
        "missing_word_cells": len(empty) - len(lost),
        "coded_missing": intake.coded_missing,
        # how it read decimal commas: it is built again the same way
        "decimal_comma": True,
        # it read them in a column of whole numbers too ("11", "48,5")
        "int_decimal_comma": True,
        # missing words left out of the count, amounts by how they are written, zero-padded codes
        # kept as text
        "by_writing": True,
    }


def unreadable_of(intake: DatasetVersion) -> dict[str, Any] | None:
    """The cells of each column the Intake could not take as values, with the texts it names."""
    details = intake.source_details or {}
    texts = details.get("unreadable_texts") or {}
    cells = details.get("unreadable_by_column") or {}
    return {
        c: {"cells": n, "texts": texts[c]} if c in texts else n for c, n in cells.items()
    } or None


def decimal_comma_of(intake: DatasetVersion) -> bool:
    """Whether an Intake read decimal commas as numbers; one recorded before it said so kept
    them as text."""
    return bool((getattr(intake, "source_details", None) or {}).get("decimal_comma", False))


def int_decimal_comma_of(intake: DatasetVersion) -> bool:
    """Whether an Intake read decimal commas in a column of whole numbers; one recorded before it
    said so kept them as text there."""
    return bool((getattr(intake, "source_details", None) or {}).get("int_decimal_comma", False))


def by_writing_of(intake: DatasetVersion) -> bool:
    """Whether an Intake read its columns by how their cells are written (``build_intake``); one
    recorded before it said so did not."""
    return bool((getattr(intake, "source_details", None) or {}).get("by_writing", False))


#: The Platform takes only CSV files whose first row names the columns (``inspect_csv``): every
#: Intake reads that row as the header, and is built again the same way.
HEADER = True


def _build(data: bytes, file_name: str, raw_sha256: str, sheet: str = "") -> IntakeResult:
    intake = build_intake(data, file_name, header=HEADER, sheet=sheet or None)
    # opening the file reads this table next: kept by the hash of its content, never built twice
    FACTS.put(INTAKE_TABLE, intake.output_sha256, intake.table_bytes())
    columns = [str(c) for c in intake.frame.columns]
    head = intake.frame.head(PERSONAL_SCAN_ROWS).astype(object)
    rows = [["" if pd.isna(v) else str(v) for v in row] for row in head.to_numpy()]
    return IntakeResult(
        intake.output_sha256,
        len(intake.frame),
        columns,
        _details(intake, raw_sha256),
        sheet,
        personal_values(columns, rows),
    )


def _build_all(data: bytes, file_name: str, raw_sha256: str) -> list[IntakeResult]:
    """An Intake of the file, or of each sheet of a workbook that reads as a table with rows; a
    sheet that does not (empty, or text the core cannot give back) stays a document of the
    original only."""
    sheets = sheet_names(data, file_name)
    if not sheets:
        return [_build(data, file_name, raw_sha256)]
    built = []
    for sheet in sheets:
        try:
            result = _build(data, file_name, raw_sha256, sheet)
        except Exception as error:  # the message may quote a cell: only its kind is logged
            logger.info("a sheet with no intake: %s", type(error).__name__)
            continue
        if result.row_count:
            built.append(result)
    return built


async def raw_bytes(store: FileStore, key: str) -> bytes:
    return b"".join([chunk async for chunk in store.open(key)])


async def _reusable(db: AsyncSession, project_id: UUID, sha256: str) -> list[DatasetVersion]:
    """The Intakes the project already holds for the first original file of these bytes."""
    original = aliased(DatasetVersion)
    first = await db.scalar(
        select(DatasetVersion.parent_version_id)
        .join(original, original.id == DatasetVersion.parent_version_id)
        .join(Dataset, Dataset.id == original.dataset_id)
        .where(
            DatasetVersion.kind == "intake",
            original.sha256 == sha256,
            Dataset.project_id == project_id,
        )
        .order_by(DatasetVersion.created_at)
        .limit(1)
    )
    if first is None:
        return []
    found = await db.scalars(
        select(DatasetVersion)
        .where(DatasetVersion.kind == "intake", DatasetVersion.parent_version_id == first)
        .order_by(DatasetVersion.created_at)
    )
    return list(found)


async def prepare_intake(
    db: AsyncSession,
    store: FileStore,
    project_id: UUID,
    storage_key: str | None,
    sha256: str,
    size: int,
) -> list[IntakeResult]:
    """The Intakes of a stored original file (one, or one per sheet of a workbook), or none: the
    file is a zip, or the core cannot give back every cell of it (logged by kind, never by
    content)."""
    if storage_key is None or PurePosixPath(storage_key).suffix.lower() not in INTAKE_EXTENSIONS:
        return []
    earlier = [e for e in await _reusable(db, project_id, sha256) if e.output_sha256]
    if earlier:
        return [
            IntakeResult(
                e.output_sha256,  # type: ignore[arg-type]
                e.row_count,
                e.column_names,
                {**(e.source_details or {}), "reused_from": str(e.id)},
                e.sheet,
                list(e.personal_values or []),
            )
            for e in earlier
        ]
    # End the transaction now so a slow read of the table does not hold a database connection.
    await db.commit()
    async with heavy_turn(size):
        data = await raw_bytes(store, storage_key)
        try:
            return await asyncio.to_thread(_build_all, data, _file_name(storage_key), sha256)
        except Exception as error:  # the message may quote a cell: only its kind is logged
            logger.warning("no intake for a received file: %s", type(error).__name__)
            return []


def intake_version(original: DatasetVersion, result: IntakeResult, user_id: UUID) -> DatasetVersion:
    """The Intake's version: numbered as its original file, its parent that file, no stored
    file."""
    return DatasetVersion(
        id=uuid4(),
        dataset_id=original.dataset_id,
        version_number=original.version_number,
        kind="intake",
        parent_version_id=original.id,
        storage_key=None,
        original_filename=original.original_filename,
        size_bytes=0,
        # No file of its own: the hash that names its data is the table's.
        sha256=result.output_sha256,
        content_sha256=None,
        row_count=result.row_count,
        column_names=result.column_names,
        source_type=original.source_type,
        source_details=result.details,
        recipe_sha256=recipe_sha256(INTAKE_RECIPE),
        output_sha256=result.output_sha256,
        sheet=result.sheet,
        personal_values=result.personal_values or None,
        checks_version=SUITE_VERSION,
        status="active",
        created_by_user_id=user_id,
    )


async def load_intake(store: FileStore, original: DatasetVersion, intake: DatasetVersion) -> Intake:
    """The Intake built again from its original file; ``IntakeBroken`` when that file cannot be
    read or the result is not the Intake recorded (it no longer gives back the original file)."""
    if original.storage_key is None or not await store.exists(original.storage_key):
        raise IntakeBroken("the original file of this Intake cannot be read")
    data = await raw_bytes(store, original.storage_key)
    # An Intake recorded before decimal commas were read as numbers kept them as text; one
    # recorded before they were read in a column of whole numbers kept them as text there.
    recorded = decimal_comma_of(intake)
    whole = int_decimal_comma_of(intake)
    for decimal_comma, int_decimal_comma in (
        (recorded, whole), (not recorded, whole), (recorded, not whole)
    ):  # fmt: skip
        try:
            built = await run_heavy(
                len(data),
                partial(
                    build_intake,
                    header=HEADER,
                    sheet=intake.sheet or None,
                    decimal_comma=decimal_comma,
                    int_decimal_comma=int_decimal_comma,
                    by_writing=by_writing_of(intake),
                ),
                data,
                _file_name(original.storage_key),
            )
        except Exception as error:
            raise IntakeBroken("the Intake no longer gives back its original file") from error
        if built.output_sha256 == intake.output_sha256:
            return built
    raise IntakeBroken("the Intake built again is not the one recorded")
