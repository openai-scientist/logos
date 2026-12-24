"""Whether a column can identify rows."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def is_row_sequence(series: pd.Series) -> bool:
    if series.isna().any() or len(series) == 0:
        return False
    if pd.to_numeric(series.iloc[:1], errors="coerce").isna().any():
        return False  # the first cell is no number: the others need not be read
    numbers = pd.Series(pd.to_numeric(series, errors="coerce").to_numpy("float64", na_value=np.nan))
    if numbers.isna().any() or not (numbers % 1 == 0).all():
        return False
    values = np.sort(numbers.to_numpy("int64"))
    return values[0] in (0, 1) and bool((np.diff(values) == 1).all())


def key_report(frame: pd.DataFrame, column: str) -> dict[str, Any]:
    """Whether a column can identify rows: unique values, missing cells, and row numbering."""
    series = frame[column]
    return {
        "unique": bool(series.dropna().is_unique),
        "missing": int(series.isna().sum()),
        "row_sequence": is_row_sequence(series),
    }
