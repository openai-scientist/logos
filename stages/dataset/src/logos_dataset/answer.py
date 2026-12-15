"""The reader-facing part of an Explore answer, built from the result of the code and what the code
did to the data: which column counts rows, which groups are small, what the answer says as a key
with its numbers, and the chart.

Nothing here holds a sentence for a reader. A summary is ``{key, params}``: the catalog that turns a
key into words lives with the surface that shows it. Every number comes from the result frame the
re-run produced, never from the model's prose.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping
from typing import Any

import numpy as np
import pandas as pd

from logos_data.params import Params

from . import charts

#: Names under which code writes the count of rows behind a group.
N_COLUMNS = ("n", "count", "n_rows", "rows", "row_count", "num_rows")
#: A result with more rows than this is a table, not a chart.
MAX_CHART_ROWS = 400
#: At most this many distinct whole numbers get one histogram bar each.
MAX_WHOLE_BARS = 50
#: A result up to this many rows is read as a set of groups with extremes.
MAX_GROUPS = 60

Reading = dict[str, Any]


def _n_column(frame: pd.DataFrame) -> str | None:
    for c in frame.columns:
        if str(c).lower() in N_COLUMNS:
            return str(c)
    return None


def _roles(
    frame: pd.DataFrame, intent: Mapping[str, Any]
) -> tuple[str | None, str | None, str | None]:
    enc = intent.get("encodings") or {}
    cols = [str(c) for c in frame.columns]
    x, y, color = (enc.get(k) if enc.get(k) in cols else None for k in ("x", "y", "color"))
    if x is None or y is None:
        n_col = _n_column(frame)
        num = [c for c in cols if pd.api.types.is_numeric_dtype(frame[c]) and c != n_col]
        cat = [c for c in cols if c not in num and c != n_col]
        x = x or (cat[0] if cat else (cols[0] if cols else None))
        y = y or (num[0] if num else None)
    return x, y, color


def _value(v: Any) -> Any:
    """A plain Python value: what a summary's params may hold."""
    if isinstance(v, (np.integer, int)) and not isinstance(v, bool):
        return int(v)
    if isinstance(v, (np.floating, float)):
        return float(v)
    return str(v)


def _is_histogram(intent: Mapping[str, Any]) -> bool:
    return "histogram" in str(intent.get("chart_type") or "").lower()


def read_answer(
    result: pd.DataFrame,
    chart_intent: Mapping[str, Any] | None,
    rows_read: int,
    effects: Mapping[str, Any] | None,
    units: Collection[str],
    min_cell: int | None = None,
) -> Reading:
    """Which column counts, the small groups, and the summary of ``result``. ``min_cell``: the
    smallest group shown as it is, the project's threshold (the suite's own when None)."""
    intent = chart_intent or {}
    n_col = _n_column(result)
    x, y, color = _roles(result, intent)
    min_cell = Params().min_cell if min_cell is None else min_cell
    flags: list[str] = []
    small: list[str] = []
    keys = set(((effects or {}).get("grain") or {}).get("keys") or [])
    per_unit = bool((x and x in units) or keys & set(units))
    if n_col and n_col != y and x and not per_unit:  # a count that is itself measured is no warning
        small = [str(v) for v in result.loc[result[n_col] < min_cell, x].tolist()]
    elif not n_col and 1 < len(result) < rows_read:
        flags.append("no_n")
    summary = _summary(result, intent, x, y, color, n_col, set(small))
    if per_unit:  # one row per unit: a unit's own rows are few by nature
        flags.append("per_unit")
    if small:
        flags.append("small")
    return {
        "n_column": n_col,
        "x": x,
        "y": y,
        "color": color,
        "small": small,
        "flags": flags,
        "summary": summary,
    }


def _summary(
    result: pd.DataFrame,
    intent: Mapping[str, Any],
    x: str | None,
    y: str | None,
    color: str | None,
    n_col: str | None,
    small: set[str],
) -> dict[str, Any]:
    if _is_histogram(intent) and x and pd.api.types.is_numeric_dtype(result[x]):
        v = pd.to_numeric(result[x], errors="coerce").dropna()
        params = {
            "x": x,
            "rows": len(v),
            "median": _value(v.median()) if len(v) else None,
            "min": _value(v.min()) if len(v) else None,
            "max": _value(v.max()) if len(v) else None,
        }
        return {"key": "answer.distribution", "params": params}
    if (
        x
        and y
        and pd.api.types.is_numeric_dtype(result[y])
        and 1 < len(result) <= MAX_GROUPS
        and not color
    ):
        ranked = result.sort_values(y, ascending=False)

        def part(row: pd.Series) -> dict[str, Any]:
            out: dict[str, Any] = {"label": _value(row[x]), "value": _value(row[y])}
            if n_col:
                out["n"] = _value(row[n_col])
                out["small"] = str(row[x]) in small
            return out

        params = {
            "x": x,
            "y": y,
            "groups": len(result),
            "top": part(ranked.iloc[0]),
            "low": part(ranked.iloc[-1]),
        }
        return {"key": "answer.extremes", "params": params}
    if len(result) == 1 and y:
        return {"key": "answer.single", "params": {"y": y, "value": _value(result.iloc[0][y])}}
    return {"key": "answer.shape", "params": {"rows": len(result), "columns": int(result.shape[1])}}


def _iso(v: Any) -> str:
    return v.isoformat() if isinstance(v, pd.Timestamp) else str(v)


def _histogram(
    result: pd.DataFrame, x: str, title: str, n: int, part: str
) -> tuple[charts.Spec | None, list[str]]:
    v = pd.to_numeric(result[x], errors="coerce").dropna().astype(float)
    if v.empty:
        return None, ["no_chart"]
    if v.nunique() <= MAX_WHOLE_BARS and bool(
        (v == v.round()).all()
    ):  # whole numbers: one bar each
        counts = v.value_counts().sort_index()
        bins = [{"start": k - 0.5, "end": k + 0.5, "count": int(c)} for k, c in counts.items()]
    else:
        edges = np.histogram_bin_edges(v, bins="auto")
        hist, _ = np.histogram(v, bins=edges)
        bins = [
            {"start": float(a), "end": float(b), "count": int(c)}
            for a, b, c in zip(edges[:-1], edges[1:], hist, strict=True)
        ]
    q = v.quantile([0, 0.25, 0.5, 0.75, 1]).tolist()
    box = {"lo": q[0], "q1": q[1], "median": q[2], "q3": q[3], "hi": q[4]}
    return charts.histogram(title, x, bins, box, n=n, part=part, layer="explore"), []


def _dates(column: pd.Series) -> bool:
    """Every x value reads as a date. A column of numbers is never a time axis."""
    if pd.api.types.is_numeric_dtype(column):
        return False
    if pd.api.types.is_datetime64_any_dtype(column):
        return True
    return bool(pd.to_datetime(column.astype(str), errors="coerce", format="mixed").notna().all())


def answer_chart(
    result: pd.DataFrame,
    reading: Mapping[str, Any],
    chart_intent: Mapping[str, Any] | None,
    title: str,
    n: int,
    part: str,
) -> tuple[charts.Spec | None, list[str]]:
    """The answer drawn by the chart builders, with the honesty rules and the schema checked."""
    intent = chart_intent or {}
    kind = str(intent.get("chart_type") or "").lower()
    x, y, color = reading["x"], reading["y"], reading["color"]
    spec: charts.Spec | None
    if _is_histogram(intent) and x and pd.api.types.is_numeric_dtype(result[x]):
        spec, problems = _histogram(result, x, title, n, part)
        if spec is None:
            return None, problems
        return spec, charts.honesty(spec) + charts.schema_errors(spec)
    if (
        not x
        or not y
        or not pd.api.types.is_numeric_dtype(result[y])
        or len(result) > MAX_CHART_ROWS
    ):
        return None, ["no_chart"]
    try:
        if "line" in kind or pd.api.types.is_datetime64_any_dtype(result[x]):
            dated = _dates(result[x])
            if not dated and not pd.api.types.is_numeric_dtype(result[x]):
                return None, ["no_chart"]
            records = [
                {
                    "x": _iso(r[x]) if dated else float(r[x]),
                    "y": float(r[y]),
                    "series": str(r[color]) if color else y,
                }
                for _, r in result.iterrows()
            ]
            spec = charts.lines(
                title, records, x_title=x, y_title=y, n=n, part=part, layer="explore",
                x_type="temporal" if dated else "quantitative",
            )  # fmt: skip
        else:
            records = [
                {"label": str(r[x]) + (f" · {r[color]}" if color else ""), "value": float(r[y])}
                for _, r in result.iterrows()
            ]
            spec = charts.bars(
                title, records, n=n, part=part, layer="explore", label_title=x, value_title=y,
                value="value",
            )  # fmt: skip
    except Exception as exc:  # noqa: BLE001 - a chart that cannot be drawn leaves the table
        return None, [f"chart: {type(exc).__name__}: {exc}"[:200]]
    return spec, charts.honesty(spec) + charts.schema_errors(spec)
