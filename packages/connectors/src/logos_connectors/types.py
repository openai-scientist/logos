"""The shapes a source hands back, shared by every kind and every caller.

They live here rather than beside one caller because a node and the Platform read the same sources
and must describe a column, a table and a stream of rows the same way. A second definition of
``Column`` would be a second answer to what a column is.
"""

from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any, Literal

__all__ = ["Column", "RowStream", "TableRef"]


@dataclass(frozen=True)
class Column:
    name: str
    type: str
    # What the column is in a time series: "time", "field" or "tag". None anywhere else.
    role: str | None = None


@dataclass(frozen=True)
class TableRef:
    schema: str
    name: str
    type: Literal["table", "view"]
    # None when the source lists its tables without saying.
    column_count: int | None


@dataclass(frozen=True)
class RowStream:
    columns: list[Column]
    # Values as the driver decoded them; the caller turns one into text.
    rows: AsyncIterator[tuple[Any, ...]]
