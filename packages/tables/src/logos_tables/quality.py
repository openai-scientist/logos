"""Quality dimensions, structured missingness, text variants and small-cell disclosure control."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import pandas as pd

from logos_tables.harmonise import normalise_text

_SIZE_KEYS = ("count", "n")


def _pending(reason: str) -> dict[str, Any]:
    return {"value": None, "reason": reason}


def profile_quality(frame: pd.DataFrame, min_cell: int) -> dict[str, Any]:
    """The five quality dimensions per column; validity and consistency wait for data checks."""
    rows = len(frame)
    columns: dict[str, Any] = {}
    for name in frame.columns:
        present = frame[name].dropna()
        if len(present) < min_cell:
            uniqueness: Any = _pending(f"fewer than {min_cell} non-missing rows")
        else:
            uniqueness = {"value": round(float(present.nunique() / len(present)), 4)}
        columns[str(name)] = {
            "completeness": {"value": round(len(present) / rows, 4) if rows else None},
            "validity": _pending("no check yet"),
            "consistency": _pending("no check yet"),
            "uniqueness": uniqueness,
        }
    dates = [c for c in frame.columns if pd.api.types.is_datetime64_any_dtype(frame[c])]
    timeliness: dict[str, Any] = _pending("not measured from the rows")
    if dates:
        years = pd.concat([frame[c].dropna().dt.year for c in dates])
        if len(years):
            timeliness = {"min_year": int(years.min()), "max_year": int(years.max())}
    return {
        "rows": rows,
        "duplicate_rows": int(frame.duplicated().sum()),
        "timeliness": timeliness,
        "columns": columns,
    }


def missingness_patterns(
    frame: pd.DataFrame, high: float, low: float, min_cell: int, max_levels: int
) -> list[dict[str, Any]]:
    """Columns whose missing cells concentrate in one level of another categorical column."""
    candidates = [
        c
        for c in frame.columns
        if not pd.api.types.is_numeric_dtype(frame[c])
        and not pd.api.types.is_datetime64_any_dtype(frame[c])
        and 2 <= frame[c].nunique() <= max_levels
    ]
    found: list[dict[str, Any]] = []
    for column in frame.columns:
        missing = frame[column].isna()
        if not missing.any():
            continue
        for by in candidates:
            if by == column:
                continue
            sizes = frame[by].value_counts()
            levels = [lv for lv, size in sizes.items() if size >= min_cell]
            if len(levels) < 2:
                continue
            shares = {lv: float(missing[frame[by] == lv].mean()) for lv in levels}
            if max(shares.values()) >= high and min(shares.values()) <= low:
                found.append(
                    {
                        "column": str(column),
                        "by": str(by),
                        "kind": "structured_missingness",
                        "levels": {str(lv): round(s, 2) for lv, s in shares.items()},
                    }
                )
    return found


def suppress_counts(counts: Mapping[str, int], min_cell: int) -> dict[str, int | None]:
    """Replace every count between 1 and ``min_cell - 1`` by None; zero stays."""
    return {k: (None if 0 < v < min_cell else v) for k, v in counts.items()}


def disclosure_violations(obj: Any, min_cell: int) -> list[str]:
    """Paths of every integer under a key ``count`` or ``n`` between 1 and ``min_cell - 1``."""
    paths: list[str] = []

    def walk(node: Any, path: str) -> None:
        if isinstance(node, dict):
            for key, value in node.items():
                here = f"{path}.{key}" if path else str(key)
                if (
                    key in _SIZE_KEYS
                    and isinstance(value, int)
                    and not isinstance(value, bool)
                    and 0 < value < min_cell
                ):
                    paths.append(here)
                else:
                    walk(value, here)
        elif isinstance(node, list | tuple):
            for i, value in enumerate(node):
                walk(value, f"{path}[{i}]")

    walk(obj, "")
    return paths


def text_variants(frame: pd.DataFrame) -> list[dict]:
    """Text columns whose cells change under ``normalise_text``: curly quotes, odd spaces."""
    found = []
    for column in frame.columns:
        series = frame[column]
        if not (pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series)):
            continue
        texts = series.dropna()
        texts = texts[texts.map(lambda v: isinstance(v, str))]
        changed = {v for v in texts.unique() if normalise_text(v) != v}
        if changed:
            found.append(
                {
                    "id": f"text:{column}",
                    "kind": "text_variants",
                    "columns": [str(column)],
                    "counts": {"n_changed": int(texts.isin(changed).sum())},
                    "source": "code",
                }
            )
    return found
