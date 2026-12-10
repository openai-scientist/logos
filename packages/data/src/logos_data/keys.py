"""Whether a column can identify rows."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def is_row_sequence(series: pd.Series) -> bool:
    if series.isna().any() or len(series) == 0:
        return False
    numbers = pd.Series(pd.to_numeric(series, errors="coerce").to_numpy("float64", na_value=np.nan))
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
        "row_sequence": is_row_sequence(series),
    }
