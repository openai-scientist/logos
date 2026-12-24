"""Each column by itself: its numbers, its values, its shape, its dates, its words, what is missing
and what lies far from the rest."""

from __future__ import annotations

from collections import Counter

import numpy as np
import pandas as pd
from scipy import stats

from logos_data.row_groups import row_groups
from logos_dataset.eda import _edges

from .common import (
    FEW_VALUES,
    MISSING,
    OTHER,
    Table,
    analysis,
    dates,
    hid,
    is_number,
    num,
    period_of,
    protect,
    ratio,
)

QUANTILES = {"min": 0, "p1": 0.01, "p5": 0.05, "q1": 0.25, "median": 0.5, "q3": 0.75,
             "p95": 0.95, "p99": 0.99, "max": 1}  # fmt: skip


def contents(t: Table) -> dict:
    """Every column on one row: what it is, how full, how varied."""
    n = max(len(t.after), 1)
    rows = []
    for c, kind in t.kinds.items():
        filled, distinct = int(t.after[c].notna().sum()), int(t.after[c].nunique())
        rows.append(
            {"column": c, "read_as": kind, "type": str(t.after[c].dtype), "filled": filled,
             "filled_share": num(filled / n), "distinct": distinct,
             "distinct_share": num(distinct / n), "added": c not in t.before.columns}
        )  # fmt: skip
    copies = int(t.after.duplicated().sum())
    return analysis(
        "contents", "What is in each column, and how full is it?", rows, {"kind": "table"},
        len(t.after), repeated_rows=copies,
        notes=[f"{copies:,} rows repeat an earlier row on every column but the outcome"],
    )  # fmt: skip


def numeric_summary(t: Table) -> dict:
    rows = []
    for c in t.of("number"):
        x = t.after[c].dropna().astype(float)
        q = x.quantile(list(QUANTILES.values())).to_numpy()
        rows.append(
            {"column": c, "n": len(x), "missing": int(t.after[c].isna().sum()),
             "distinct": int(x.nunique()), "mean": num(x.mean()), "sd": num(x.std()),
             **{k: num(v) for k, v in zip(QUANTILES, q, strict=True)},
             "skew": num(x.skew()), "kurtosis": num(x.kurt()),
             "zeros": int((x == 0).sum()), "negatives": int((x < 0).sum())}
        )  # fmt: skip
    return analysis(
        "numeric_summary", "How is each number spread?", rows,
        {"kind": "box", "y": "column", "low": "p5", "q1": "q1", "mid": "median", "q3": "q3",
         "high": "p95"}, len(t.after), skipped=t.left_out("number"),
    )  # fmt: skip


def levels(t: Table) -> dict:
    """Every value of every category, and of every number of few values."""
    few = {c for c in t.of("number") if t.after[c].nunique() <= FEW_VALUES}
    rows, small_rows, small_groups, by = [], 0, 0, {}
    for c in (c for c in t.groups if t.kinds[c] == "category" or c in few):
        g, so_far = t.groups[c], 0
        hide = protect(g.sizes, t.min_cell, [n == MISSING for n in g.names])
        # the rows whose count is not shown, and the groups held back or folded unnamed
        named = sum(bool(x) and n != OTHER for x, n in zip(hide, g.names, strict=True))
        column = (int(g.sizes[hide].sum()), g.small_groups + int(named))
        small_rows, small_groups = small_rows + column[0], small_groups + column[1]
        if any(column):
            by[c] = {"rows": column[0], "groups": column[1]}
        for i, (name, count) in enumerate(zip(g.names, g.sizes, strict=True)):
            so_far += int(count)
            tiny = bool(hide[i])
            rows.append(
                {"column": c, "level": name, "order": i, "count": None if tiny else int(count),
                 "share": None if tiny else num(count / len(t.after)),
                 "cumulative": num(so_far / len(t.after))}
            )  # fmt: skip
    return analysis(
        "levels", "Which values does each category take, and how often?", rows,
        {"kind": "bar", "facet": "column", "y": "level", "x": "share", "sort": "order"},
        len(t.after), hidden=hid(small_rows, small_groups, t.min_cell, by),
        skipped=[x for x in t.left_out("category") if x["column"] not in few],
    )  # fmt: skip


def _numbers(frame: pd.DataFrame, c: str) -> np.ndarray | None:
    if c not in frame or not is_number(frame[c]):
        return None
    x = frame[c].dropna().to_numpy(dtype=float)
    x = x[np.isfinite(x)]
    return x if len(x) else None


def distributions(t: Table) -> dict:
    """The shape of each number, as it came and as it is, on the same edges: those of the two
    tables together, so no value falls outside."""
    rows, small_rows, small_bins, by = [], 0, 0, {}
    for c in t.of("number", "constant"):
        was, now = _numbers(t.before, c), _numbers(t.after, c)
        if now is None:
            continue
        same = was is not None and np.array_equal(was, now)
        sides = [("unchanged" if same else "after", now)]
        if was is not None and not same:
            sides.insert(0, ("before", was))
        edges = _edges(np.concatenate([x for _, x in sides]), False)
        for when, x in sides:
            counts, _ = np.histogram(x, edges)
            few = protect(counts, t.min_cell)
            small_rows += int(counts[few].sum())
            small_bins += int(few.sum())
            if few.any():
                was_ = by.get(c, {"rows": 0, "groups": 0})
                by[c] = {"rows": was_["rows"] + int(counts[few].sum()),
                         "groups": was_["groups"] + int(few.sum())}  # fmt: skip
            rows += [
                {"column": c, "when": when, "from": num(a), "to": num(b),
                 "count": None if tiny else int(k)}
                for a, b, k, tiny in zip(edges[:-1], edges[1:], counts, few, strict=True)
            ]  # fmt: skip
    return analysis(
        "distributions", "What shape has each number, and did cleaning change it?", rows,
        {"kind": "histogram", "facet": "column", "x": "from", "x2": "to", "y": "count",
         "color": "when"}, len(t.after), table="both",
        hidden=hid(small_rows, small_bins, t.min_cell, by),
        skipped=t.left_out("number", "constant"),
    )  # fmt: skip


def before_after(t: Table) -> dict:
    """Every column side by side, as it came and as it is."""
    rows = []
    compared = ("present", "type", "missing", "distinct", "mean", "median", "sd")
    for c in dict.fromkeys([*map(str, t.before.columns), *map(str, t.after.columns)]):
        row: dict = {"column": c}
        for when, frame in (("before", t.before), ("after", t.after)):
            row[f"present_{when}"] = c in frame
            if c not in frame:
                continue
            row[f"type_{when}"] = str(frame[c].dtype)
            row[f"missing_{when}"] = int(frame[c].isna().sum())
            row[f"distinct_{when}"] = int(frame[c].nunique())
            x = _numbers(frame, c)
            if x is not None:
                row[f"mean_{when}"], row[f"median_{when}"] = num(x.mean()), num(np.median(x))
                row[f"sd_{when}"] = num(x.std(ddof=1)) if len(x) > 1 else None
        row["changed"] = any(row.get(f"{k}_before") != row.get(f"{k}_after") for k in compared)
        rows.append(row)
    return analysis(
        "before_after", "What did cleaning change in each column?", rows,
        {"kind": "dumbbell", "y": "column", "x": "missing_before", "x2": "missing_after"},
        len(t.after), table="both", rows_before=len(t.before), rows_after=len(t.after),
    )  # fmt: skip


def outliers(t: Table) -> dict:
    """Values beyond the whiskers (1.5 interquartile ranges), and what they do to the mean."""
    rows, skipped = [], t.left_out("number")
    for c in t.of("number"):
        x = _numbers(t.after, c)
        q1, q3 = np.quantile(x, [0.25, 0.75])
        if q3 == q1:
            skipped.append({"column": c, "why": "its middle half is a single value"})
            continue
        low, high = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
        kept = x[(x >= low) & (x <= high)]
        rows.append(
            {"column": c, "below": int((x < low).sum()), "above": int((x > high).sum()),
             "share": num(1 - len(kept) / len(x)), "fence_low": num(low), "fence_high": num(high),
             "mean": num(x.mean()), "mean_without": num(kept.mean()),
             "sd": num(x.std()), "sd_without": num(kept.std())}
        )  # fmt: skip
    return analysis(
        "outliers", "Which numbers hold values far from the rest, and do they move the mean?",
        rows, {"kind": "dumbbell", "y": "column", "x": "mean", "x2": "mean_without"},
        len(t.after), skipped=skipped, notes=["far from the rest is not wrong: it is worth a look"],
    )  # fmt: skip


# ---- dates, texts, identifiers -------------------------------------------------------------------


def calendar(t: Table) -> dict:
    """Each date column: the rows of every year, month, week, day, weekday and hour it covers."""
    rows, spans, small_rows, small_days = [], [], 0, 0
    for c in t.of("date"):
        when = dates(t.after[c]).dropna()
        if when.empty:
            continue
        days = when.dt.normalize().drop_duplicates().sort_values()
        spans.append(
            {"column": c, "first": str(when.min()), "last": str(when.max()),
             "days_covered": len(days), "longest_gap_days": num(days.diff().dt.days.max()),
             "unread": int(t.after[c].notna().sum() - len(when)), "step": period_of(when)}
        )  # fmt: skip
        cuts = {
            "year": when.dt.year, "month": when.dt.to_period("M").astype(str),
            "week": when.dt.to_period("W").astype(str), "day": when.dt.date.astype(str),
            "month_of_year": when.dt.month, "weekday": when.dt.dayofweek + 1,
        }  # fmt: skip
        if (when != when.dt.normalize()).any():
            cuts["hour"] = when.dt.hour
        for by, values in cuts.items():
            counted = values.value_counts().sort_index()
            hide = protect(counted.to_numpy(), t.min_cell)
            for (k, v), tiny in zip(counted.items(), hide, strict=True):
                if tiny:
                    small_rows, small_days = small_rows + int(v), small_days + 1
                rows.append({"column": c, "by": by, "period": str(k),
                             "count": None if tiny else int(v)})  # fmt: skip
    return analysis(
        "calendar", "When were the rows recorded, and are there gaps or seasons?", rows,
        {"kind": "line", "facet": ["column", "by"], "x": "period", "y": "count"}, len(t.after),
        hidden=hid(small_rows, small_days, t.min_cell), spans=spans,
        notes=["hidden counts each small period once for each way of cutting the dates "
               "(year, month, week, day, month of year, weekday, hour), so a row may be "
               "counted under several"],
        empty="no column reads as a date",
    )  # fmt: skip


def texts(t: Table) -> dict:
    """Each free text: its length, what repeats, and every word enough rows share."""
    rows, sizes, small = [], [], 0
    for c in t.of("text"):
        held = t.after[c].dropna().astype(str).str.strip()
        words = held.str.lower().str.findall(r"[^\W\d_]{2,}")
        q = words.str.len().quantile([0, 0.25, 0.5, 0.75, 1]).to_list()
        sizes.append(
            {"column": c, "n": len(held), "blank": int((held == "").sum()),
             "repeated": int(held.duplicated().sum()),
             **{k: num(v) for k, v in zip(("min", "q1", "median", "q3", "max"), q, strict=True)}}
        )  # fmt: skip
        seen = Counter(w for row in words for w in set(row))
        # two words side by side: a phrase several rows share says more than either word
        phrases = Counter(
            f"{x} {y}" for row in words for x, y in set(zip(row, row[1:], strict=False))
        )
        small += sum(v < t.min_cell for v in seen.values())
        small += sum(v < t.min_cell for v in phrases.values())
        rows += [
            {"column": c, "word": w, "rows": v, "share": num(v / len(held)), "words": 1}
            for w, v in seen.most_common()
            if v >= t.min_cell
        ]
        rows += [
            {"column": c, "word": w, "rows": v, "share": num(v / len(held)), "words": 2}
            for w, v in phrases.most_common()
            if v >= t.min_cell
        ]
    return analysis(
        "texts", "What do the free texts talk about, and how long are they?", rows,
        {"kind": "bar", "facet": "column", "y": "word", "x": "rows"}, len(t.after),
        hidden=hid(0, small, t.min_cell), lengths=sizes, empty="no column reads as free text",
    )  # fmt: skip


def identifiers(t: Table) -> dict:
    """How many rows each identifier has: one means a row is a case."""
    rows = []
    for c in t.of("identifier"):
        times = t.after[c].value_counts().value_counts().sort_index()
        rows += [
            {"column": c, "rows_each": int(k), "identifiers": int(v), "rows": int(k) * int(v)}
            for k, v in times.items()
        ]
    return analysis(
        "identifiers", "Does one case appear on several rows?", rows,
        {"kind": "bar", "facet": "column", "x": "rows_each", "y": "identifiers"}, len(t.after),
        empty="no column reads as an identifier: whether a case repeats cannot be counted",
    )  # fmt: skip


# ---- what is missing -----------------------------------------------------------------------------


def missing(t: Table) -> dict:
    rows = []
    for c in t.kinds:
        for when, frame in (("before", t.before), ("after", t.after)):
            if c in frame:
                k = int(frame[c].isna().sum())
                rows.append({"column": c, "when": when, "missing": k,
                             "share": num(k / max(len(frame), 1))})  # fmt: skip
    return analysis(
        "missing", "Where are values missing, as the file came and once read rightly?", rows,
        {"kind": "bar", "y": "column", "x": "share", "color": "when"}, len(t.after), table="both",
    )  # fmt: skip


def missing_at_random(t: Table) -> dict:
    """Little's test of whether the numbers are missing completely at random: do the rows of each
    pattern of empty cells have the means the whole has? An approximation: the means and the
    covariance come from the cells that are filled (pairwise), not from maximum likelihood."""
    numbers = [c for c in t.of("number") if t.after[c].notna().sum() > 1]
    x = t.after[numbers].astype(float) if numbers else pd.DataFrame()
    question = "Are the numbers missing completely at random?"
    draw = {"kind": "table"}
    if x.empty or not x.isna().any().any() or x.shape[1] < 2:
        why = "no number has an empty cell" if not x.empty else "fewer than two numbers"
        return analysis("missing_at_random", question, [], draw, len(t.after), empty=why)
    mean, cov = x.mean().to_numpy(), x.cov().to_numpy()
    empty = x.isna().to_numpy()
    patterns, where = row_groups(empty)[:2]
    statistic, df, rows = 0.0, 0, []
    for k, pattern in enumerate(patterns):
        seen = ~pattern
        at = where == k
        n = int(at.sum())
        if not seen.any():
            continue
        gap = x.to_numpy()[at][:, seen].mean(axis=0) - mean[seen]
        inner = cov[np.ix_(seen, seen)]
        try:
            part = float(n * gap @ np.linalg.pinv(inner) @ gap)
        except np.linalg.LinAlgError:
            continue
        statistic += part
        df += int(seen.sum())
        rows.append({"empty": [c for c, e in zip(numbers, pattern, strict=True) if e],
                     "rows": n if n >= t.min_cell else None,
                     "distance": num(part, 4) if n >= t.min_cell else None})  # fmt: skip
    df -= len(numbers)
    p = float(stats.chi2.sf(statistic, df)) if df > 0 else None
    return analysis(
        "missing_at_random", question, rows, draw, len(t.after),
        result={"chi2": num(statistic, 4), "df": df, "p_value": p,
                "completely_at_random": None if p is None else bool(p >= 0.05)},
        notes=["Little's test, approximated: means and covariances of the filled cells, not "
               "maximum likelihood", "a small p says the gaps are not completely at random; a "
               "large one does not show that they are: gaps that depend on the missing values "
               "themselves cannot be seen from the data", "numbers only"],
    )  # fmt: skip


def missing_together(t: Table) -> dict:
    """The patterns of empty cells: which columns are empty in the same rows."""
    empty = t.after.loc[:, t.after.isna().any()].isna()
    rows, small_rows, small = [], 0, 0
    if empty.shape[1]:
        packed, where = np.unique(
            np.packbits(empty.to_numpy(), axis=1), axis=0, return_inverse=True
        )
        counts = np.bincount(where.ravel(), minlength=len(packed))
        flags = np.unpackbits(packed, axis=1, count=empty.shape[1]).astype(bool)
        hide = protect(counts, t.min_cell)
        for i in np.argsort(-counts):
            if hide[i]:
                small_rows, small = small_rows + int(counts[i]), small + 1
                continue
            rows.append(
                {"columns": [str(c) for c in empty.columns[flags[i]]], "count": int(counts[i]),
                 "share": num(counts[i] / len(empty))}
            )  # fmt: skip
    return analysis(
        "missing_together", "Are values missing in the same rows?", rows,
        {"kind": "upset", "sets": "columns", "y": "count"}, len(t.after),
        hidden=hid(small_rows, small, t.min_cell),
        empty="every pattern of empty cells is too rare to show"
        if empty.shape[1] else "no column has an empty cell",
    )  # fmt: skip


def missing_with(t: Table) -> dict:
    """For each column with empty cells, the columns that go with their being empty: 0 says the
    gaps look the same whatever the other column holds."""
    rows = []
    for c in t.kinds:
        gone = t.after[c].isna().to_numpy(dtype=float)
        if min(gone.sum(), len(gone) - gone.sum()) < t.min_cell:
            continue
        for other, g in t.groups.items():
            # a flag made from the column's own gaps says nothing new of them
            if other == c or other.startswith(f"{c}__"):
                continue
            shares = np.bincount(g.codes, weights=gone, minlength=len(g.names))
            shares = shares[g.sizes >= t.min_cell] / g.sizes[g.sizes >= t.min_cell]
            rows.append(
                {"missing": c, "goes_with": other,
                 "strength": num(ratio(g.codes, len(g.names), gone), 4),
                 "lowest_share": num(shares.min(), 4) if len(shares) else None,
                 "highest_share": num(shares.max(), 4) if len(shares) else None}
            )  # fmt: skip
    rows.sort(key=lambda r: -r["strength"])
    return analysis(
        "missing_with", "Is a value missing more often for some rows than for others?", rows,
        {"kind": "heatmap", "x": "goes_with", "y": "missing", "color": "strength"}, len(t.after),
        empty="no column has enough empty cells to compare",
        notes=["gaps that go with another column are not random: leaving those rows out, or "
               "filling them with one number, can bias a result"],
    )  # fmt: skip


ALL = (contents, numeric_summary, levels, distributions, before_after, outliers, calendar, texts,
       identifiers, missing, missing_together, missing_with, missing_at_random)  # fmt: skip
