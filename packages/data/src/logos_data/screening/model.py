"""What a screening check is: an id, a category, a severity and a function over one prepared table.

The shape follows OHDSI's Data Quality Dashboard: each check has a Kahn category and a threshold
given by the caller, compares a count of violations with a number of rows, and answers "not
applicable" with a reason when a table cannot be judged, so "no finding" always means "looked and
found nothing". A count between 1 and ``min_cell - 1`` leaves as None, and a share computed from
such a count leaves as the share of ``min_cell`` rows, so that the share and the row count cannot
be multiplied back into the small count."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pandas as pd
from pydantic import BaseModel, Field

from logos_data.related import TOO_FEW_ROWS as TOO_FEW_ROWS

Answer = dict[str, Any]
NOT_READ = "not_read"  # a column the check is not given the values of, or cannot read
CHECK_FAILED = "check_failed"  # the check raised; its message may quote a cell, so it stays here
DECIMALS = 6


class ScreeningArgs(BaseModel):
    numeric: list[str]  # columns the profile reads as numbers
    outcomes: list[str] = []  # their values are read only by a check that declares it
    # columns whose values hold several answers or free text: their values name no group of rows
    not_groups: list[str] = []
    # columns someone stated group rows (units sharing a context): the only candidates of the
    # cluster check
    groupings: list[str] = []
    min_cell: int = Field(ge=1)
    max_levels: int = Field(ge=2)  # most levels of a column read as categories
    max_columns: int = Field(ge=2)  # most columns of a check whose cost grows with their square
    co_missing_jaccard: float = Field(gt=0, le=1)  # overlap of two missing masks that is reported
    order_alpha: float = Field(0.01, gt=0, lt=1)  # level of the shuffle test of the column order
    mcar_alpha: float = Field(gt=0, lt=1)  # p-value of Little's test below which it is reported
    little_max_columns: int = Field(ge=2)  # most numeric columns of Little's test
    bounds: dict[str, tuple[float, float]] = {}  # the bounds a file or the researcher states
    ordinal_max_levels: int = Field(ge=2)  # most steps of a scale of whole numbers from 1
    zero_excess_min: float = Field(gt=0, le=1)  # zeros of a count above its fit that are reported
    zero_share_min: float = Field(gt=0, le=1)  # zeros of a column with decimals that are reported
    floor_ceiling_share: float = Field(gt=0, le=1)  # share at an end of a scale that is reported
    floor_ceiling_min_levels: int = Field(ge=3)  # fewest distinct values for that reading
    rare_event_share: float = Field(gt=0, le=0.5)  # smaller class of two below which it is reported
    sparse_level_rows: int = Field(ge=2)  # rows below which a level is sparse
    sparse_level_thin_rows: int = Field(ge=2)  # rows below which a level's contrast is unreliable
    sparse_level_thin_even_ratio: float = Field(gt=0, le=1)  # of an even split, also needed
    sparse_level_thin_share: float = Field(gt=0, lt=1)  # share of parameters on thin levels
    cluster_min_units: int = Field(ge=2)  # fewest units of a column read as a cluster
    dates: list[str] = []  # columns that order the rows in time
    linear_vif: float = Field(gt=1)  # variance inflation factor that is reported
    linear_max_missing: float = Field(ge=0, le=1)  # most missing share of a column read for it


@dataclass(frozen=True)
class Table:
    """One table prepared for the checks. ``numeric`` and ``categorical`` are the measured columns:
    no identifier and no outcome is in them."""

    frame: pd.DataFrame
    numeric: list[str]
    categorical: list[str]
    args: ScreeningArgs
    # the cells as the file gave them, for a check that reads each column alone
    raw: pd.DataFrame = field(default_factory=pd.DataFrame)


@dataclass(frozen=True)
class Hit:
    """What a check found about ``columns``: raw counts, the number it rests on, and the levels of
    a column it names."""

    columns: list[str]
    counts: dict[str, int | None]
    statistic: dict[str, Any] | None = None
    levels: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class Skip:
    """Why a check could not judge ``columns``."""

    columns: list[str]
    reason: str


@dataclass(frozen=True)
class Clear:
    """A check that read ``columns`` and found nothing: the counts it read and the largest value of
    its statistic. It is no finding; it says that the absence of one is a reading, not a gap."""

    columns: list[str]
    counts: dict[str, int | None]
    statistic: dict[str, Any] | None = None


Found = Hit | Skip | Clear


def shown_share(count: int, rows: int, min_cell: int) -> float:
    """``count / rows``, or ``min_cell / rows`` for a count between 1 and ``min_cell - 1``. A count
    that leaves fewer than ``min_cell`` of the rows shows as if ``min_cell`` were left."""
    if 0 < count < min_cell:
        count = min_cell
    elif count and 0 < rows - count < min_cell:
        count = rows - min_cell
    return round(count / rows, DECIMALS)
