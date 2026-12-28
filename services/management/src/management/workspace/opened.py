"""Which rows kept aside somebody in the project already opened, by the original row and not by
the id of the split: opening 20% of a table and splitting it again at 30% leaves the overlap seen.
Question, Design and Execution all read ``rows_opened``, so one split has one answer.

An opening names the seal it opened. Two seals over the same rows are compared row by row, from
the positions written with each publication (``positions``). Where a row cannot be followed (a
version published before the positions were written, the rows in another order, a split made on a
table derived from the opened one), every row counts as seen: a confirmation is never claimed on
rows nobody can show unopened."""

from __future__ import annotations

import base64
import zlib
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any
from uuid import UUID

import numpy as np
from logos_data.objects import Seal
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from management.datasets.models import SEALED_POSITIONS, DatasetVersion
from management.workspace.models import StudyRecord
from management.workspace.record import CORE, parse

#: the records of an opening: by an Explore confirmation, or by an Execution family's
OPENINGS = ("explore.confirmation_opened", "execution.seal_opened")
#: said with every initial conclusion: what it is, and what stands beside it
UNOPENED = (
    "It was read on the rows that were open from the start, and the decision to stop here came "
    "after seeing it. The rows kept aside for a final check were not opened."
)


@dataclass(frozen=True)
class Opened:
    """``rows``: how many of the rows kept aside were opened, None when they cannot be told apart.
    ``same_split``: they were opened under this very split."""

    rows: int | None
    same_split: bool

    @property
    def text(self) -> str:
        """What happened, for another split of the same rows; empty for this one."""
        if self.same_split:
            return ""
        if self.rows is None:
            return ("another split of the same data was opened, and which of these rows it held "
                    "cannot be told")  # fmt: skip
        return f"{self.rows} of these rows were opened under another split of the same data"


def positions(mask: np.ndarray) -> str:
    """The rows of a split table that are kept aside, one bit each."""
    return base64.b64encode(zlib.compress(np.packbits(mask).tobytes())).decode()


def _mask(kept: str) -> np.ndarray:
    return np.unpackbits(np.frombuffer(zlib.decompress(base64.b64decode(kept)), dtype=np.uint8))


def _same_table(a: Seal, b: Seal) -> bool:
    """Both seals were decided on one table, its rows in one order."""
    return a.rows == b.rows and (a.tier1_sha256 == b.tier1_sha256 or a.raw_sha256 == b.raw_sha256)


async def _parts(db: AsyncSession, ids: Iterable[str]) -> dict[str, list[DatasetVersion]]:
    """The published versions of each seal."""
    key = DatasetVersion.source_details[("seal_part", "seal_id")].as_string()
    found: dict[str, list[DatasetVersion]] = {}
    for version in await db.scalars(select(DatasetVersion).where(key.in_(list(ids)))):
        found.setdefault(version.source_details["seal_part"]["seal_id"], []).append(version)
    return found


async def line_root(db: AsyncSession, version: DatasetVersion) -> UUID:
    """The raw file a version comes from: each raw file is one line of the lineage."""
    current_version = version
    while current_version.parent_version_id is not None:
        parent = await db.get(DatasetVersion, current_version.parent_version_id)
        if parent is None:
            break
        current_version = parent
    return current_version.id


async def _roots(db: AsyncSession, versions: list[DatasetVersion]) -> set[UUID]:
    return {await line_root(db, v) for v in versions}


def _kept(versions: list[DatasetVersion]) -> np.ndarray | None:
    held: list[Any] = [v.source_details["seal_part"].get(SEALED_POSITIONS) for v in versions]
    return next((_mask(x) for x in held if x), None)


async def rows_opened(db: AsyncSession, project_id: UUID, seal_id: str) -> Opened | None:
    """Whether rows kept aside by ``seal_id`` were opened in the project, None when none was."""
    ids = set(
        await db.scalars(
            select(StudyRecord.payload["seal_id"].as_string())
            .where(StudyRecord.study_id == project_id, StudyRecord.kind.in_(OPENINGS))
            .distinct()
        )
    ) - {None}
    if not ids:
        return None
    if seal_id in ids:
        return Opened(None, same_split=True)
    seals = {
        seal.id: seal
        for payload in await db.scalars(  # a deleted dataset leaves its seal with no core line
            select(StudyRecord.payload).where(
                StudyRecord.study_id == project_id, StudyRecord.object_kind == "data.seal"
            )
        )
        if CORE in payload and isinstance(seal := parse(payload[CORE]), Seal)
    }
    own = seals.get(seal_id)
    versions = await _parts(db, {seal_id, *ids})
    mine = _kept(versions.get(seal_id, []))
    roots = await _roots(db, versions.get(seal_id, []))
    seen: np.ndarray | None = None
    for other in sorted(ids):
        theirs, held = seals.get(other), versions.get(other, [])
        if own is not None and theirs is not None and _same_table(own, theirs):
            kept = _kept(held)
            if mine is None or kept is None or len(mine) != len(kept):
                return Opened(None, same_split=False)
            seen = kept if seen is None else seen | kept
            continue
        same_rows = own and theirs and own.rows_sha256 and own.rows_sha256 == theirs.rows_sha256
        others = await _roots(db, held)
        if same_rows or not (roots and others) or roots & others:
            return Opened(None, same_split=False)
    if mine is None or seen is None or not (overlap := int((mine & seen).sum())):
        return None
    return Opened(overlap, same_split=False)
