"""What the rows of a run look like, in aggregates: the steps from the data version to the rows
analysed, the characteristics of those rows (Table 1), the balance of two groups and the
outcome's distribution. Computed by the platform on the rows the run read, never by the agent;
every count shown is zero or at least ``min_rows``, and a level held by fewer rows joins "other"."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from logos_data.cells import is_class, keeps, main_unit, unit_codes, unit_columns
from logos_design import own, survey
from logos_design.check import blanks
from logos_design.model import Protocol

#: the script that computes the curves of the figures in the sandbox, after the scorer
CURVES = Path(__file__).with_name("sandbox") / "curves.py"
BINS = 20
LEVELS_SHOWN = 6
#: why rows are not in the estimate, by step of the count
LEFT = {
    "group_missing": "the group was blank",
    "outside_groups": "they are in neither group",
    "exposure_missing": "the amount was blank",
    "outcome_missing": "the outcome was blank",
    "held_equal_missing": "a column held equal was blank",
    "weight_missing": "they have no weight above zero",
}


def _finite(x: float) -> float | None:
    return float(x) if np.isfinite(x) else None


def outcome_of(protocol: Protocol, table: pd.DataFrame) -> pd.Series | None:
    name = protocol.decisions.outcome or protocol.data.outcome
    if not name or name not in table:
        return None
    raw = table[name]
    if protocol.data.outcome_kind == "binary":
        hit = pd.Series(is_class(raw, protocol.data.positive_class).astype(float), raw.index)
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


def _blank_outcomes(
    y: pd.Series, masks: dict[str, np.ndarray], binary: bool, min_rows: int
) -> list[dict[str, Any]]:
    """By group: how many rows have no outcome, and what the known ones are, so that what the
    blank ones would have to be can be read against them (``family.if_blanks_differ``). Where one
    group has too few blank ones to show, each is given the most it could have (``most``): the
    other all of them, this one as many as are never shown. None when neither can be shown."""
    out = []
    blanks_in = {name: n for name, m in masks.items() if (n := int(y[m].isna().sum()))}
    total, hidden = sum(blanks_in.values()), any(n < min_rows for n in blanks_in.values())
    if all(n < min_rows for n in blanks_in.values()):
        return []
    for name, blank in blanks_in.items():
        known = y[masks[name]].dropna()
        if hidden:
            blank = min_rows - 1 if blank < min_rows else total
        if min((int(known.sum()), int((1 - known).sum())) if binary else (len(known),)) < min_rows:
            return []
        g = {"group": name, "blank": blank, "known": len(known), "mean": float(known.mean())}
        if not binary and 0.05 * len(known) >= min_rows:  # no end rests on fewer rows
            low, high = np.quantile(known, [0.05, 0.95])
            g |= {"low": float(low), "high": float(high)}
        out.append(g | ({"most": True} if hidden else {}))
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
    held = unit_columns(table, by, protocol.validation.group_together)
    codes = unit_codes(held, list(held)) if by else {}
    unit = main_unit(codes) if by else None
    flow = [{"step": "version", "rows": rows_total}]
    if rows_sealed:
        aside = rows_sealed if part == "development" else rows_total - rows_sealed
        flow.append({"step": "other_part", "rows": rows_total - aside, "dropped": aside})
    keep = np.ones(len(table), dtype=bool)
    masks: dict[str, np.ndarray] = {}

    def leave(step: str, stays: np.ndarray) -> None:
        nonlocal keep
        gone = int((keep & ~stays).sum())
        keep &= stays
        flow.append({"step": step, "rows": int(keep.sum()), "dropped": gone})

    if groups is not None:
        a = keeps(table, groups.a)  # a row both groups name counts in the first, as in the run
        masks = {groups.a_label: a, groups.b_label: keeps(table, groups.b) & ~a}
        in_one = np.logical_or.reduce(list(masks.values()))
        named = list(dict.fromkeys(f.column for f in [*groups.a, *groups.b]))
        blank = table[named].isna().any(axis=1).to_numpy() & ~in_one
        if blank.any():
            leave("group_missing", ~blank)
        leave("outside_groups", in_one)
    amount = protocol.decisions.exposure if groups is None else None
    if amount is not None:
        leave("exposure_missing", table[amount.column].notna().to_numpy())
    weight = (survey.drawing(protocol.data) or {}).get("weight")
    blanks_of = []
    # only where the estimate is the plain difference of two means or shares: elsewhere a blank
    # row does not count by its number alone
    plain = not (protocol.adjust_for or weight or own.estimator(protocol.decisions))
    if y is not None and plain:
        sides = {k: m[keep] for k, m in masks.items()}
        binary = protocol.data.outcome_kind == "binary"
        blanks_of = _blank_outcomes(y[keep], sides, binary, min_rows)
    if y is not None:
        leave("outcome_missing", y.notna().to_numpy())
    held = [c for c in protocol.adjust_for if c in table]
    drawn = None
    if (groups or amount) and held and table.loc[keep, held].isna().any(axis=None):
        if blanks(protocol):
            drawn = int(table.loc[keep, held].isna().any(axis=1).sum())
        else:
            leave("held_equal_missing", table[held].notna().all(axis=1).to_numpy())
    if survey.followed(protocol.question_type, protocol.decisions) and weight in table:
        leave("weight_missing", (pd.to_numeric(table[weight], errors="coerce") > 0).to_numpy())
    flow = [
        {**s, "dropped": None if 0 < s.get("dropped", 0) < min_rows else s.get("dropped", 0)}
        for s in flow
    ]
    used = table[keep]
    masks = {k: m[keep] for k, m in masks.items()}
    columns = list(protocol.features or protocol.adjust_for)
    if not columns and groups is not None:  # the first table of the plan names them
        columns = list(protocol.tables[0].rows) if protocol.tables else []
    if amount is not None:
        columns = [amount.column, *columns]
    columns = [c for c in columns if c in used]
    out: dict[str, Any] = {
        "part": part,
        "rows": int(len(used)),
        "units": len(np.unique(codes[unit][keep])) if unit else None,
        "unit": by,
        "flow": flow,
        # every one of ``rows`` is read; these had a blank cell of a column held equal filled
        **({"rows_with_drawn_cells": drawn} if drawn else {}),
        **({"blank_outcomes": blanks_of} if blanks_of else {}),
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
        if amount is not None and pd.api.types.is_numeric_dtype(used[amount.column]):
            # the outcome in each quarter of the amount: what the relation looks like in the rows
            quarter = pd.qcut(used[amount.column].astype(float), 4, duplicates="drop")
            named = {
                f"{amount.column} up to {q.right:.3g}": values[(quarter == q).to_numpy()]
                for q in quarter.cat.categories
            } or named
        out["outcome"] = _spread(named, binary, min_rows)
    return out
