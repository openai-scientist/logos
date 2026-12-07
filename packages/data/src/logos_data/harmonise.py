"""Reading the numbers of a column."""

from __future__ import annotations

import pandas as pd


def numbers_of(series: pd.Series) -> pd.Series:
    """``pd.to_numeric(series, errors="coerce")`` with each distinct text read once: a survey
    column holds a few hundred distinct texts over tens of thousands of rows, and a text reads the
    same whatever the cells around it are."""
    if not pd.api.types.is_string_dtype(series):
        return pd.to_numeric(series, errors="coerce")
    codes, texts = pd.factorize(series)
    if len(texts) == 0:
        return pd.to_numeric(series, errors="coerce")
    parsed = pd.to_numeric(pd.Series(texts), errors="coerce")
    return pd.Series(
        parsed.array.take(codes, allow_fill=True), index=series.index, name=series.name
    )
