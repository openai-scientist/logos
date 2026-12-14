"""What the rows of a run look like, in aggregates: the steps from the data version to the rows
analysed, the characteristics of those rows (Table 1), the balance of two groups and the
outcome's distribution. Computed by the platform on the rows the run read, never by the agent;
every count shown is zero or at least ``min_rows``, and a level held by fewer rows joins "other"."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from logos_design.model import Protocol, RowFilter

#: the script that computes the curves of the figures in the sandbox, after the scorer
CURVES = Path(__file__).with_name("sandbox") / "curves.py"
BINS = 20
LEVELS_SHOWN = 6


def _finite(x: float) -> float | None:
    return float(x) if np.isfinite(x) else None


def _mask(table: pd.DataFrame, filters: list[RowFilter]) -> np.ndarray:
    keep = np.ones(len(table), dtype=bool)
    for f in filters:
        c = table[f.column]
        found = {
            "in": lambda c=c, f=f: c.isin(f.value),
            "not_in": lambda c=c, f=f: ~c.isin(f.value),
            "==": lambda c=c, f=f: c == f.value,
            "!=": lambda c=c, f=f: c != f.value,
            "<": lambda c=c, f=f: c < f.value,
            "<=": lambda c=c, f=f: c <= f.value,
            ">": lambda c=c, f=f: c > f.value,
            ">=": lambda c=c, f=f: c >= f.value,
        }[f.op]()
        keep &= found.fillna(False).to_numpy(dtype=bool)
    return keep


def outcome_of(protocol: Protocol, table: pd.DataFrame) -> pd.Series | None:
    name = protocol.decisions.outcome or protocol.data.outcome
    if not name or name not in table:
        return None
    raw = table[name]
    if protocol.data.outcome_kind == "binary":
        hit = (raw.astype(str) == str(protocol.data.positive_class)).astype(float)
        return hit.where(raw.notna(), np.nan)
    return pd.to_numeric(raw, errors="coerce")


def _column(values: pd.Series, min_rows: int) -> dict[str, Any]:
    seen = values.dropna()
    out: dict[str, Any] = {"missing": float(values.isna().mean()) if len(values) else None}
    if pd.api.types.is_bool_dtype(seen) or not pd.api.types.is_numeric_dtype(seen):
        counts = seen.astype(str).value_counts()
        shown = counts[counts >= min_rows].head(LEVELS_SHOWN)
        rest = len(seen) - int(shown.sum())
        levels = [{"level": str(k), "share": float(v / len(seen))} for k, v in shown.items()]
        if rest >= min_rows:
            levels.append({"level": None, "share": rest / len(seen)})
        return {**out, "kind": "category", "levels": levels, "distinct": int(len(counts))}
    if len(seen) < min_rows:
        return {**out, "kind": "number"}
    q = seen.astype(float).quantile([0.25, 0.5, 0.75])
    return {
        **out,
        "kind": "number",
        "mean": _finite(seen.mean()),
        "sd": _finite(seen.std()),
        "q25": _finite(q[0.25]),
        "median": _finite(q[0.5]),
        "q75": _finite(q[0.75]),
    }


def apart(a: pd.Series, b: pd.Series) -> float | None:
    """The standardized difference of a column between two groups; for a category, the largest
    over its levels (Austin 2009)."""
    a, b = a.dropna(), b.dropna()
    if len(a) < 2 or len(b) < 2:
        return None
    if pd.api.types.is_numeric_dtype(a) and not pd.api.types.is_bool_dtype(a):
        spread = np.sqrt((a.astype(float).var() + b.astype(float).var()) / 2)
        return _finite((a.mean() - b.mean()) / spread) if spread > 0 else None
    found = []
    for level in set(a.astype(str)) | set(b.astype(str)):
        p, q = float((a.astype(str) == level).mean()), float((b.astype(str) == level).mean())
        spread = np.sqrt((p * (1 - p) + q * (1 - q)) / 2)
        if spread > 0:
            found.append((p - q) / spread)
    return _finite(max(found, key=abs)) if found else None


def _spread(values: dict[str, pd.Series], binary: bool, min_rows: int) -> list[dict[str, Any]]:
    """The distribution of the outcome in each named group, over shared bins."""
    out = []
    if binary:
        for name, v in values.items():
            n, k = len(v), int(v.sum())
            if n < min_rows or 0 < k < min_rows or 0 < n - k < min_rows:
                continue
            out.append({"group": name, "n": n, "share": k / n})
        return out
    every = pd.concat(list(values.values())) if values else pd.Series(dtype=float)
    if len(every) < min_rows:
        return []
    low, high = np.quantile(every, [0.01, 0.99])
    edges = np.linspace(low, high, BINS + 1) if high > low else np.array([low - 0.5, low + 0.5])
    for name, v in values.items():
        if len(v) < min_rows:
            continue
        counts = np.histogram(np.clip(v, edges[0], edges[-1]), bins=edges)[0]
        out.append(
            {
                "group": name,
                "n": len(v),
                "mean": _finite(v.mean()),
                "sd": _finite(v.std()),
                "bins": [
                    {
                        "from": float(a),
                        "to": float(b),
                        "share": float(c / len(v)) if c == 0 or c >= min_rows else None,
                    }
                    for a, b, c in zip(edges[:-1], edges[1:], counts, strict=True)
                ],
            }
        )
    return out


def describe(
    protocol: Protocol,
    table: pd.DataFrame,
    *,
    rows_total: int,
    rows_sealed: int,
    min_rows: int,
    part: str,
) -> dict[str, Any]:
    """The aggregates of the rows one run scored: on the sealed part, the sealed rows alone."""
    y = outcome_of(protocol, table)
    groups = protocol.decisions.groups
    by = [c for c in protocol.validation.group_by if c in table]
    flow = [{"step": "version", "rows": rows_total}]
    if rows_sealed:
        aside = rows_sealed if part == "development" else rows_total - rows_sealed
        flow.append({"step": "other_part", "rows": rows_total - aside, "dropped": aside})
    keep = np.ones(len(table), dtype=bool)
    masks: dict[str, np.ndarray] = {}
    if groups is not None:
        masks = {groups.a_label: _mask(table, groups.a), groups.b_label: _mask(table, groups.b)}
        keep &= np.logical_or.reduce(list(masks.values()))
        flow.append(
            {"step": "outside_groups", "rows": int(keep.sum()), "dropped": int((~keep).sum())}
        )
    if y is not None:
        known = y.notna().to_numpy()
        flow.append(
            {
                "step": "outcome_missing",
                "rows": int((keep & known).sum()),
                "dropped": int((keep & ~known).sum()),
            }
        )
        keep &= known
    flow = [
        {**s, "dropped": None if 0 < s.get("dropped", 0) < min_rows else s.get("dropped", 0)}
        for s in flow
    ]
    used = table[keep]
    masks = {k: m[keep] for k, m in masks.items()}
    columns = list(protocol.features or protocol.adjust_for)
    if not columns and groups is not None:  # the first table of the plan names them
        columns = list(protocol.tables[0].rows) if protocol.tables else []
    columns = [c for c in columns if c in used]
    out: dict[str, Any] = {
        "part": part,
        "rows": int(len(used)),
        "units": int(len(used[by].drop_duplicates())) if by else None,
        "unit": by,
        "flow": flow,
        "columns": [],
        "outcome": [],
    }
    binary = protocol.data.outcome_kind == "binary"
    for c in columns:
        entry = {"column": c, **_column(used[c], min_rows)}
        if masks:
            (na, ma), (nb, mb) = masks.items()
            entry["groups"] = {
                na: _column(used[c][ma], min_rows),
                nb: _column(used[c][mb], min_rows),
            }
            entry["apart"] = apart(used[c][ma], used[c][mb])
        out["columns"].append(entry)
    if y is not None and protocol.question_type != "cluster":
        values = y[keep]
        named = {k: values[m] for k, m in masks.items()} if masks else {"all": values}
        out["outcome"] = _spread(named, binary, min_rows)
    return out
