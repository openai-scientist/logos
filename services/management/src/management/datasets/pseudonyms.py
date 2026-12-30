"""Personal data in a table that is about to be read by the explorer.

The preview replaces a personal cell by ``[REDACTED]``. An analysis needs a little more: how many
people there are, which rows are the same person, which rows of two tables match. So each value
gets a code (``hidden-1``, ``hidden-2``, ...), the same one everywhere it appears in one read, and
the value itself never leaves the server. What counts as personal is what the preview says it is:
the decisions somebody made on the dataset's columns, then the column's name and its cells.
"""

from __future__ import annotations

import dataclasses
import io
from typing import TYPE_CHECKING
from uuid import UUID

import pandas as pd
from fastapi.concurrency import run_in_threadpool
from sqlalchemy.ext.asyncio import AsyncSession

from management.datasets.models import DatasetVersion
from management.datasets.personal_columns import stored_overrides
from management.datasets.personal_names import guess_personal_column
from management.datasets.preview import _cell, _personal_value
from management.projects.settings_service import effective_section

if TYPE_CHECKING:
    from management.workspace.data.formulator import Table

PREFIX = "hidden-"


class Pseudonyms:
    """The codes of one read: tables read together share them, so they can still be joined."""

    def __init__(self) -> None:
        self._codes: dict[str, str] = {}

    def _code(self, value: object) -> str:
        return self._codes.setdefault(_cell(value).strip(), f"{PREFIX}{len(self._codes) + 1}")

    def _column(self, name: str, column: pd.Series, decided: dict[str, bool]) -> pd.Series | None:
        """The column with codes in place of its personal values; None when it has none."""
        personal = decided.get(name, guess_personal_column(name))
        if not personal and name in decided:
            return None
        values = column.dropna().unique()
        if personal:
            codes = {value: self._code(value) for value in values if _cell(value).strip()}
        elif pd.api.types.is_bool_dtype(column) or pd.api.types.is_datetime64_any_dtype(column):
            return None
        else:
            codes = {value: self._code(value) for value in values if _personal_value(_cell(value))}
            # A measurement can have as many digits as a phone number: a column of numbers is
            # personal only when every one of them reads so.
            if pd.api.types.is_numeric_dtype(column) and len(codes) < len(values):
                return None
        if not codes:
            return None
        return pd.Series(
            [None if pd.isna(v) else codes.get(v, _cell(v)) for v in column],
            index=column.index,
            dtype=object,
        )

    def frame(self, frame: pd.DataFrame, decided: dict[str, bool]) -> list[str]:
        """Replace the personal values of ``frame`` in place; the columns that had some."""
        hidden = []
        for name in frame.columns:
            coded = self._column(str(name), frame[name], decided)
            if coded is not None:
                frame[name] = coded
                hidden.append(str(name))
        return hidden

    def table(self, read: Table, decided: dict[str, bool]) -> Table:
        frame = pd.read_parquet(io.BytesIO(read.parquet))
        hidden = self.frame(frame, decided)
        if not hidden:
            return read
        buffer = io.BytesIO()
        frame.to_parquet(buffer, index=False)
        return dataclasses.replace(read, parquet=buffer.getvalue(), personal=tuple(hidden))


async def pseudonyms(db: AsyncSession, project_id: UUID) -> Pseudonyms | None:
    """The codes for a read in this project; None when it does not mask personal data."""
    data = await effective_section(db, project_id, "data")
    return Pseudonyms() if data["pii"] and data["mask"] else None


async def without_personal_data(
    db: AsyncSession, codes: Pseudonyms | None, dataset_id: UUID, read: Table
) -> Table:
    if codes is None:
        return read
    decided = await stored_overrides(db, dataset_id)
    return await run_in_threadpool(codes.table, read, decided)


async def workspace_read(
    db: AsyncSession, project_id: UUID, version_id: str | None, read: Table
) -> Table:
    """The table of a data Workspace, as the explorer may read it."""
    codes = await pseudonyms(db, project_id)
    if codes is None:
        return read
    version = await db.get(DatasetVersion, UUID(version_id)) if version_id else None
    decided = await stored_overrides(db, version.dataset_id) if version else {}
    return await run_in_threadpool(codes.table, read, decided)


def told(question: str, columns: list[str]) -> str:
    """The question, with what the explorer must know about the codes it will find."""
    if not columns:
        return question
    return (
        f"{question}\n\nPersonal data is hidden: in {', '.join(columns)} a code such as "
        f"{PREFIX}1 stands for each value, the same code for the same value. Count, group and "
        "join by it as usual, never treat it as a number, and do not guess the value behind it. "
        "When the answer shows these codes, say that the personal values are hidden."
    )
