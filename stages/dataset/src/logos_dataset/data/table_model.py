"""Keys and joins between sources."""

from __future__ import annotations

from typing import Any, Literal

import pandas as pd
from pydantic import BaseModel

from logos_dataset.data.sources import SourceInfo

Cardinality = Literal["1:1", "1:n", "n:1", "n:m"]


class JoinVerdict(BaseModel):
    allowed: bool
    reason: str | None = None
    cardinality: Cardinality | None = None
    match_rate: float | None = None
    orphans_left: int | None = None
    orphans_right: int | None = None


def _is_row_sequence(series: pd.Series) -> bool:
    if series.isna().any() or len(series) == 0:
        return False
    numbers = pd.to_numeric(series, errors="coerce")
    if numbers.isna().any() or not (numbers % 1 == 0).all():
        return False
    values = set(numbers.astype("int64"))
    n = len(series)
    return values == set(range(1, n + 1)) or values == set(range(n))


def key_report(frame: pd.DataFrame, column: str) -> dict[str, Any]:
    """Whether a column can identify rows: unique values, missing cells, and row numbering."""
    series = frame[column]
    return {
        "unique": bool(series.dropna().is_unique),
        "missing": int(series.isna().sum()),
        "row_sequence": _is_row_sequence(series),
    }


def evaluate_join(
    left: pd.DataFrame,
    right: pd.DataFrame,
    left_info: SourceInfo,
    right_info: SourceInfo,
    key: str,
) -> JoinVerdict:
    if "validation" in (left_info.role, right_info.role):
        return JoinVerdict(
            allowed=False,
            reason="a validation source is never joined; harmonise it instead",
        )
    for frame in (left, right):
        if key in frame.columns and _is_row_sequence(frame[key]):
            return JoinVerdict(
                allowed=False,
                reason=f"{key} is row numbering, not an identifier across sources",
            )
    for frame, info in ((left, left_info), (right, right_info)):
        if key not in frame.columns:
            return JoinVerdict(
                allowed=False, reason=f"the key column {key} is missing in {info.id}"
            )

    left_keys = left[key].dropna()
    right_keys = right[key].dropna()
    left_one = bool(left_keys.is_unique)
    right_one = bool(right_keys.is_unique)
    cardinality: Cardinality
    if left_one and right_one:
        cardinality = "1:1"
    elif left_one:
        cardinality = "1:n"
    elif right_one:
        cardinality = "n:1"
    else:
        cardinality = "n:m"
    in_right = left_keys.isin(set(right_keys))
    in_left = right_keys.isin(set(left_keys))
    return JoinVerdict(
        allowed=True,
        cardinality=cardinality,
        match_rate=round(float(in_right.mean()), 4) if len(left_keys) else 0.0,
        orphans_left=int((~in_right).sum()),
        orphans_right=int((~in_left).sum()),
    )
