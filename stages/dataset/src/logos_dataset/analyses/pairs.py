"""The columns together, and along the rows: every pair, what repeats what, and what changes from
the start of the file to its end."""

from __future__ import annotations

from itertools import combinations
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from .common import (
    Groups,
    Table,
    Z,
    analysis,
    cramers_v,
    dates,
    hid,
    num,
    parts_of,
    period_of,
    protect,
    protect_table,
    ratio,
)


def crossed(g: Groups, h: Groups) -> np.ndarray:
    """The rows in each crossing of two groupings."""
    size = len(h.names)
    flat = np.bincount(g.codes * size + h.codes, minlength=len(g.names) * size)
    return flat.reshape(len(g.names), size)


def fisher_interval(r: float, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """The interval of a rank correlation at ``1 - alpha`` (Fisher's z, Fieller's variance)."""
    half = (Z if alpha == 0.05 else stats.norm.ppf(1 - alpha / 2)) * np.sqrt(1.06 / (n - 3))
    z = np.arctanh(np.clip(r, -0.999999, 0.999999))
    return float(np.tanh(z - half)), float(np.tanh(z + half))


def associations(t: Table) -> dict:
    """Every pair, from 0 to 1 in ``strength``: Spearman between two numbers (with Pearson beside
    it), bias-corrected Cramér's V between two groups, the corrected correlation ratio between a
    number and a group."""
    numbers = t.of("number")
    groups = {c: g for c, g in t.groups.items() if t.kinds[c] != "number"}
    read = [c for c in t.kinds if c in numbers or c in groups]
    x = t.after[numbers].astype(float) if numbers else pd.DataFrame(index=t.after.index)
    ranks, straight = x.corr("spearman").to_numpy(), x.corr().to_numpy()
    held = x.notna().to_numpy(dtype=float)
    both = held.T @ held
    place = {c: i for i, c in enumerate(numbers)}
    cells = {c: x[c].to_numpy() for c in numbers}
    rows = []
    for a, b in combinations(read, 2):
        if a in place and b in place:
            i, j = place[a], place[b]
            n, r, line = int(both[i, j]), ranks[i, j], straight[i, j]
            if n < 4 or not np.isfinite(r):
                continue
            low, high = fisher_interval(r, n)
            row = {"measure": "spearman", "value": num(r, 4), "low": num(low, 4),
                   "high": num(high, 4), "pearson": num(line, 4),
                   "bent": bool(abs(abs(r) - abs(line)) > 0.1)}  # fmt: skip
        elif a in groups and b in groups:
            n = len(t.after)
            row = {"measure": "cramers_v",
                   "value": num(cramers_v(crossed(groups[a], groups[b])), 4)}  # fmt: skip
        else:
            c, k = (a, b) if a in place else (b, a)
            g, n = groups[k], int(held[:, place[c]].sum())
            row = {"measure": "correlation_ratio",
                   "value": num(ratio(g.codes, len(g.names), cells[c]), 4)}  # fmt: skip
        rows.append({"a": a, "b": b, "n": n, **row, "strength": num(abs(row["value"]), 4)})
    rows.sort(key=lambda r: -r["strength"])
    return analysis(
        "associations", "Which columns go together?", rows,
        {"kind": "heatmap", "x": "a", "y": "b", "color": "strength", "facet": "measure"},
        len(t.after), skipped=t.left_out("number", "category", "date"),
        empty="fewer than two columns to compare",
        notes=["compare strengths within one measure: the three are not one scale",
               "bent: the relation is far from a straight line, or a few values carry it"],
    )  # fmt: skip


def repeated_columns(t: Table) -> dict:
    """How well the other numbers reproduce each number (variance inflation)."""
    x = t.after[t.of("number")].astype(float)
    sparse = [c for c in x.columns if x[c].notna().mean() < 0.5]
    x = x.drop(columns=sparse).dropna()
    flat = [c for c in x.columns if x[c].nunique() <= 1]
    x = x.drop(columns=flat)
    skipped = t.left_out("number")
    skipped += [{"column": c, "why": "empty on half the rows or more"} for c in sparse]
    skipped += [{"column": c, "why": "one value on the rows complete in every number"}
                for c in flat]  # fmt: skip
    rows = []
    if x.shape[1] >= 2 and len(x) > x.shape[1] + 1:
        c = np.corrcoef(x.to_numpy(), rowvar=False)
        exact = np.linalg.matrix_rank(c) < len(c)
        inverse = None if exact else np.linalg.inv(c)
        for i, name in enumerate(x.columns):
            near = int(np.argmax(np.abs(np.where(np.arange(len(c)) == i, 0, c[i]))))
            vif = None if exact else inverse[i, i]
            rows.append(
                {"column": name, "vif": num(vif, 3),
                 "explained_by_others": None if exact else num(1 - 1 / vif, 4),
                 "closest": str(x.columns[near]), "closest_correlation": num(c[i, near], 4)}
            )  # fmt: skip
        rows.sort(key=lambda r: -(r["vif"] or abs(r["closest_correlation"])))
    return analysis(
        "repeated_columns", "Do some numbers say the same thing twice?", rows,
        {"kind": "bar", "y": "column", "x": "vif"}, len(x), skipped=skipped,
        empty="fewer than two numbers with enough complete rows",
        notes=["read on the rows complete in every number; above 10 is usually called strong",
               "no vif: one number is an exact combination of the others"],
    )  # fmt: skip


# ---- along the rows and over time ----------------------------------------------------------------


def _along(
    t: Table, part: np.ndarray, key: str, question: str, notes: list[str], **more: Any
) -> dict:
    rows = []
    sizes = np.bincount(part)
    small = sizes[(sizes > 0) & (sizes < t.min_cell)]
    cut_rows = cut_parts = 0
    for c, kind in t.kinds.items():
        if kind == "number":
            by = t.after[c].astype(float).groupby(part)
            q, held, mean = by.quantile([0.25, 0.5, 0.75]).unstack(), by.count(), by.mean()
            rows += [
                {"column": c, "part": int(k), "mean": num(mean[k]), "q1": num(v[0.25]),
                 "median": num(v[0.5]), "q3": num(v[0.75]), "n": int(held[k])}
                for k, v in q.iterrows() if held[k] >= t.min_cell
            ]  # fmt: skip
            thin = held[(held > 0) & (held < t.min_cell)]
            cut_rows, cut_parts = cut_rows + int(thin.sum()), cut_parts + len(thin)
        elif kind == "category" and c in t.groups:
            g = t.groups[c]
            table = crossed(Groups(part, [""] * len(sizes)), g)
            for k in np.flatnonzero(sizes >= t.min_cell):
                hide = protect(table[k], t.min_cell)
                rows += [
                    {"column": c, "part": int(k), "level": name,
                     "share": None if tiny else num(v / sizes[k]), "n": int(sizes[k])}
                    for name, v, tiny in zip(g.names, table[k], hide, strict=True)
                ]  # fmt: skip
            cut_rows, cut_parts = cut_rows + int(small.sum()), cut_parts + len(small)
    return analysis(
        key, question, rows,
        {"kind": "line", "facet": "column", "x": "part", "y": ["median", "share"],
         "color": "level"},
        len(t.after), skipped=t.left_out("number", "category"), notes=notes,
        hidden=hid(cut_rows, cut_parts, t.min_cell) if cut_parts else None, **more,
    )  # fmt: skip


def along_the_rows(t: Table) -> dict:
    """Each column in equal parts of the rows, in file order."""
    return _along(
        t, parts_of(len(t.after), t.min_cell), "along_the_rows",
        "Do the data change from the start of the file to its end?",
        ["parts are equal cuts of the rows in file order: they are periods only when the file is "
         "in time order"],
    )  # fmt: skip


def along_time(t: Table) -> list[dict]:
    """The same in calendar periods, once for each date column."""
    out = []
    for c in t.of("date"):
        when = dates(t.after[c])
        periods = when.dt.to_period(period_of(when))
        names = sorted(periods.dropna().unique())
        place = {p: i + 1 for i, p in enumerate(names)}
        keep = periods.notna().to_numpy()
        inside = Table(t.before, t.after.loc[keep], t.min_cell, t.roles)
        part = periods[keep].map(place).to_numpy(dtype=np.int64)
        out.append(_along(inside, part, f"along_time:{c}", f"Do the data change over {c}?", [],
                          periods=[str(p) for p in names]))  # fmt: skip
    return out


def _sides(t: Table, first: np.ndarray, second: np.ndarray) -> list[dict]:
    """Every column on two sets of rows: 0 the same, 1 nothing in common."""
    rows = []
    for c, kind in t.kinds.items():
        if kind == "number":
            a = t.after[c][first].dropna().astype(float)
            b = t.after[c][second].dropna().astype(float)
            if min(len(a), len(b)) < t.min_cell:
                continue
            found = stats.ks_2samp(a, b, method="asymp")
            rows.append({"column": c, "measure": "ks", "change": num(found.statistic, 4),
                         "p_value": float(found.pvalue), "first_median": num(a.median()),
                         "second_median": num(b.median())})  # fmt: skip
        elif c in t.groups:
            g = t.groups[c]
            a = np.bincount(g.codes[first], minlength=len(g.names)) / first.sum()
            b = np.bincount(g.codes[second], minlength=len(g.names)) / second.sum()
            rows.append({"column": c, "measure": "total_variation",
                         "change": num(np.abs(a - b).sum() / 2, 4)})  # fmt: skip
    return sorted(rows, key=lambda r: -r["change"])


def drift(t: Table) -> dict:
    """Every column, the first fifth of the rows against the last."""
    n = len(t.after)
    at = np.arange(n)
    few = n // 5 < 4 * t.min_cell
    return analysis(
        "drift", "Which columns differ most between the first rows and the last?",
        _sides(t, at < n // 5, at >= n - n // 5) if n // 5 else [],
        {"kind": "bar", "y": "column", "x": "change"}, n,
        skipped=t.left_out("number", "category", "date"),
        empty="fewer than five rows: no fifth to compare",
        notes=["0: the same; 1: nothing in common",
               *([f"each fifth holds {n // 5} rows: the distance swings widely on so few"]
                 if few else [])],
    )  # fmt: skip


def open_and_sealed(t: Table, opened: np.ndarray) -> dict:
    """Every column on the rows read so far and on those kept aside. It reads no outcome."""
    enough = min(opened.sum(), (~opened).sum()) >= t.min_cell
    return analysis(
        "open_and_sealed", "Do the rows kept aside look like the rows that were read?",
        _sides(t, opened, ~opened) if enough else [],
        {"kind": "bar", "y": "column", "x": "change"}, len(t.after),
        empty="no rows are kept aside",
        notes=["first: the rows read; second: the rows kept aside",
               "reads no outcome: the rows kept aside stay sealed for it"],
    )  # fmt: skip


def pair(t: Table, a: str, b: str) -> dict:
    """Two columns in detail: the rows in each crossing of their groups."""
    question = f"How do {a} and {b} go together?"
    draw = {"kind": "heatmap", "x": "a", "y": "b", "color": "count"}
    unread = [c for c in (a, b) if c not in t.groups]
    if unread:
        why = f"{', '.join(unread)} cannot be read in groups"
        return analysis(f"pair:{a}:{b}", question, [], draw, len(t.after), empty=why)
    g, h = t.groups[a], t.groups[b]
    table = crossed(g, h)
    expected = np.outer(table.sum(1), table.sum(0)) / max(table.sum(), 1)
    tiny = protect_table(table, t.min_cell)
    rows = [
        {"a": g.names[i], "b": h.names[j], "count": None if tiny[i, j] else int(table[i, j]),
         "share_of_a": None if tiny[i, j] else num(table[i, j] / max(table[i].sum(), 1), 4),
         "against_chance": None if tiny[i, j] or not expected[i, j]
         else num(table[i, j] / expected[i, j], 3)}
        for i, j in np.ndindex(table.shape)
    ]  # fmt: skip
    return analysis(
        f"pair:{a}:{b}", question, rows, draw, len(t.after), columns=[a, b],
        hidden=hid(table[tiny].sum(), tiny.sum(), t.min_cell), smooth=_smooth(t, a, b),
        smooth_draw={"kind": "line", "x": "x", "y": "median", "low": "q1", "high": "q3"},
    )  # fmt: skip


def _smooth(t: Table, a: str, b: str, bins: int = 20) -> list[dict[str, Any]]:
    """For two numbers: the median of ``b`` (and its quartiles) along ``a``, in equal-count bins of
    ``a`` of at least ``min_cell`` rows each: the shape of the relation, bent or not, with no
    model."""
    if t.kinds.get(a) != "number" or t.kinds.get(b) != "number":
        return []
    xy = t.after[[a, b]].astype(float).dropna()
    if len(xy) < 2 * t.min_cell:
        return []
    count = int(np.clip(len(xy) // t.min_cell, 2, bins))
    cut = pd.qcut(xy[a].rank(method="first"), count, labels=False)
    out = []
    for _, part in xy.groupby(cut):
        q = part[b].quantile([0.25, 0.5, 0.75]).to_numpy()
        out.append({"x": num(part[a].median()), "from": num(part[a].min()),
                    "to": num(part[a].max()), "median": num(q[1]), "q1": num(q[0]),
                    "q3": num(q[2]), "n": int(len(part))})  # fmt: skip
    return out


def together(associations_made: dict, least: float = 0.8) -> dict:
    """Columns that say nearly the same thing, gathered: each group holds the columns joined by a
    chain of pairs at ``least`` or more, on any of the three measures of ``associations``."""
    pairs_ = [r for r in associations_made["rows"] if (r["strength"] or 0) >= least]
    group: dict[str, set[str]] = {}
    for r in pairs_:
        joined = group.get(r["a"], {r["a"]}) | group.get(r["b"], {r["b"]})
        for c in joined:
            group[c] = joined
    seen, rows = set(), []
    for members in group.values():
        key = frozenset(members)
        if key in seen:
            continue
        seen.add(key)
        inside = [r for r in pairs_ if r["a"] in members and r["b"] in members]
        rows.append(
            {"group": len(rows) + 1, "columns": sorted(members), "size": len(members),
             "pairs": [{"a": r["a"], "b": r["b"], "measure": r["measure"],
                        "strength": r["strength"]} for r in inside],
             "weakest_link": min(r["strength"] for r in inside)}
        )  # fmt: skip
    rows.sort(key=lambda r: -r["size"])
    return analysis(
        "collinear_groups", "Which columns say nearly the same thing?", rows,
        {"kind": "network", "nodes": "columns", "edges": "pairs", "weight": "strength"},
        associations_made["n"], skipped=associations_made.get("skipped"),
        empty=f"no two columns go together at {least} or more",
        notes=[f"joined at strength {least} or more on any measure of associations; a chain joins "
               "two columns that are not close themselves (weakest_link)",
               "keep one of each group in a regression, or join them: their separate effects "
               "cannot be told apart"],
    )  # fmt: skip


ALL = (associations, repeated_columns, along_the_rows, drift)
