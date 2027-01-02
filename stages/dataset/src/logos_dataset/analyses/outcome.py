"""The columns beside an outcome, on the rows its gate allows: what it looks like, how strongly each
column goes with it and whether that holds from one part of the rows to the next, every group, every
pair of columns, and how far a plain model gets.

For a caller whose outcome was already opened through its gate. It describes and explores: each
analysis says how many comparisons it makes, and a relation found here is a lead to test on the rows
kept aside. A share that rests on fewer than ``min_cell`` cases is not given: the row says so
(``few_cases``)."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from itertools import combinations
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from logos_data.cells import is_class
from logos_data.units import whole_units
from logos_dataset import mining
from logos_dataset.eda import _edges

from .common import (
    FEW_VALUES,
    Table,
    Z,
    analysis,
    cramers_v,
    failed,
    hid,
    is_number,
    num,
    parts_of,
    period_of,
    protect,
    ratio,
)
from .pairs import fisher_interval

EXPLORATORY = "found by looking: a lead to test on the rows kept aside, not a result"
INDEPENDENT = "intervals are 95% and take each row as a case of its own"


@dataclass
class Beside:
    """The table and the outcome on the same rows, where the outcome is known. ``positive``: the
    class counted, when one is named. ``known``: for each column, whether it is known before the
    outcome (None when nobody said)."""

    table: Table
    y: pd.Series
    positive: str | None
    part: str
    known: dict[str, bool | None]

    @cached_property
    def kind(self) -> str:
        """``two classes``, ``classes``, ``ordered`` (a number of few values), ``number`` or
        ``date``."""
        if pd.api.types.is_datetime64_any_dtype(self.y):
            return "date"
        distinct = self.y.nunique()
        if distinct == 2:
            return "two classes"
        if is_number(self.y):
            return "ordered" if distinct <= FEW_VALUES else "number"
        return "classes"

    @cached_property
    def counted(self) -> str | None:
        """The class counted of two: the one named, else the rarer."""
        if self.kind != "two classes":
            return None
        if self.positive is not None and is_class(self.y, self.positive).any():
            return str(self.positive)
        return str(self.y.value_counts().index[-1])

    @cached_property
    def scores(self) -> dict[str | None, np.ndarray]:
        """What is averaged in a group: 1 for the class counted (each class in turn when there are
        more than two, the commonest ``levels_max`` as for any column), or the value itself of a
        number."""
        if self.kind == "number":
            return {None: self.y.to_numpy(dtype=float)}
        if self.kind == "two classes":
            return {self.counted: is_class(self.y, self.counted).astype(float)}
        order = self.y.value_counts()
        if self.kind == "ordered":
            order = order.sort_index()
        order = order[order >= self.table.min_cell].index[: SUBGROUPS.levels_max]
        return {str(c): (self.y == c).to_numpy(dtype=float) for c in order}

    @cached_property
    def number(self) -> np.ndarray | None:
        """The outcome on one ordered scale, where it has one."""
        if self.kind in ("number", "ordered"):
            return self.y.to_numpy(dtype=float)
        return next(iter(self.scores.values())) if self.kind == "two classes" else None

    @cached_property
    def rows_part(self) -> np.ndarray:
        return parts_of(len(self.y), self.table.min_cell * 4, 10)

    def about(self, comparisons: int) -> dict[str, Any]:
        return {"part": self.part, "outcome": str(self.y.name), "outcome_kind": self.kind,
                "counted": self.counted, "comparisons": int(comparisons)}  # fmt: skip

    def estimate(self, values: np.ndarray) -> dict[str, Any]:
        """The mean or the share of a group with its interval; a share of few cases is withheld."""
        n, least = len(values), self.table.min_cell
        if self.kind == "number":
            mean = float(values.mean())
            half = stats.t.ppf(0.975, n - 1) * values.std(ddof=1) / np.sqrt(n) if n > 1 else np.nan
            q = np.quantile(values, [0.25, 0.5, 0.75])
            return {"value": num(mean), "low": num(mean - half), "high": num(mean + half), "n": n,
                    "q1": num(q[0]), "median": num(q[1]), "q3": num(q[2])}  # fmt: skip
        hits = int(values.sum())
        if min(hits, n - hits) < least:  # one label for every small cell
            return {"value": None, "low": None, "high": None, "n": n,
                    "few_cases": f"fewer than {least}"}  # fmt: skip
        share, z2 = hits / n, Z * Z
        middle = (share + z2 / (2 * n)) / (1 + z2 / n)
        half = Z * np.sqrt(share * (1 - share) / n + z2 / (4 * n * n)) / (1 + z2 / n)
        return {"value": num(share), "low": num(middle - half), "high": num(middle + half), "n": n}


# ---- the outcome itself --------------------------------------------------------------------------


def shape(b: Beside) -> dict:
    if b.kind == "number":
        y = b.y.to_numpy(dtype=float)
        edges = _edges(y, False)
        counts, _ = np.histogram(y, edges)
        tiny = protect(counts, b.table.min_cell)
        bins = zip(edges[:-1], edges[1:], counts, tiny, strict=True)
        rows = [{"from": num(lo), "to": num(hi), "count": None if x else int(k)}
                for lo, hi, k, x in bins]  # fmt: skip
        hidden = hid(counts[tiny].sum(), tiny.sum(), b.table.min_cell)
        draw = {"kind": "histogram", "x": "from", "x2": "to", "y": "count"}
    else:
        counts = b.y.astype(str).value_counts()
        back = protect(counts.to_numpy(), b.table.min_cell)
        small = counts[back]
        rows = [{"class": k, "count": int(v), "share": num(v / len(b.y))}
                for (k, v), x in zip(counts.items(), back, strict=True) if not x]  # fmt: skip
        hidden = hid(small.sum(), len(small), b.table.min_cell)
        draw = {"kind": "bar", "y": "class", "x": "share"}
    return analysis("outcome_shape", f"What does {b.y.name} look like?", rows, draw, len(b.y),
                    hidden=hidden, **b.about(0))  # fmt: skip


def _shown(b: Beside, values: np.ndarray, held: bool) -> dict[str, Any]:
    """The estimate of a cell, or, for a small one, the one label of a small cell."""
    found = b.estimate(values)
    if not held:
        return found
    return {**WITHHELD, "n": len(values), "few_cases": f"fewer than {b.table.min_cell}"}


def _over(b: Beside, part: np.ndarray, key: str, question: str, **more: Any) -> dict:
    names = np.unique(part)
    back = _small(b, *_tables(b, [[part == k for k in names]]))
    rows = [
        {"class": c, "part": int(k), **_shown(b, score[part == k], back[0, j, i])}
        for i, (c, score) in enumerate(b.scores.items())
        for j, k in enumerate(names)
        if k > 0 and (part == k).sum() >= b.table.min_cell
    ]
    overall = [{"class": c, **b.estimate(s)} for c, s in b.scores.items()]
    return analysis(
        key, question, rows,
        {"kind": "line", "x": "part", "y": "value", "low": "low", "high": "high",
         "color": "class"},
        len(b.y), overall=overall, notes=[INDEPENDENT], **more, **b.about(len(rows)),
    )  # fmt: skip


def along_the_rows(b: Beside) -> dict:
    return _over(b, b.rows_part, "outcome_along_the_rows",
                 f"Does {b.y.name} change along the rows?")  # fmt: skip


def along_time(b: Beside) -> list[dict]:
    out = []
    for c in b.table.of("date"):
        when = b.table.dates(c)
        periods = when.dt.to_period(period_of(when))
        names = sorted(periods.dropna().unique())
        part = periods.map({p: i + 1 for i, p in enumerate(names)}).fillna(0)
        out.append(_over(b, part.to_numpy(dtype=np.int64), f"outcome_along_time:{c}",
                         f"Does {b.y.name} change over {c}?",
                         periods=[str(p) for p in names]))  # fmt: skip
    return out


# ---- each column ---------------------------------------------------------------------------------


def _strength(b: Beside, codes: np.ndarray, size: int, rows: np.ndarray) -> float | None:
    """How far the groups settle the outcome, from 0 to 1, on one scale for every column. None
    where it cannot be read: the column or the outcome takes one value on these rows."""
    if len(np.unique(codes[rows])) < 2 or b.y[rows].nunique() < 2:
        return None
    if b.number is not None:
        return ratio(codes[rows], size, b.number[rows])
    y, classes = pd.factorize(b.y[rows])
    table = np.bincount(codes[rows] * len(classes) + y, minlength=size * len(classes))
    return cramers_v(table.reshape(size, len(classes)))


def _direction(b: Beside, c: str, rows: np.ndarray, tests: int = 1) -> dict[str, Any] | None:
    """Which way a number goes with the outcome on ``rows``: ``up``, ``down`` or ``not clear`` when
    the interval of its rank correlation holds 0. ``tests``: the intervals read together, each
    widened for them (Bonferroni)."""
    x = b.table.after[c].to_numpy(dtype=float)[rows]
    y = b.number[rows]
    held = np.isfinite(x)
    x, y = x[held], y[held]
    # the interval needs four rows; fewer than that says nothing of a direction
    if len(x) < 4 or len(np.unique(x)) < 2 or len(np.unique(y)) < 2:
        return None
    r = stats.spearmanr(x, y).statistic
    low, high = fisher_interval(r, len(x), 0.05 / tests)
    way = "up" if low > 0 else "down" if high < 0 else "not clear"
    return {"value": num(r, 4), "low": num(low, 4), "high": num(high, 4), "way": way,
            "n": int(len(x))}  # fmt: skip


def relations(b: Beside) -> dict:
    """Each column beside the outcome, over all the rows and inside each part of them. ``holds``:
    ``reverses`` when it clearly goes up in one part and down in another, ``same way`` when every
    clear part agrees with the whole, ``not clear`` otherwise (None: a category has no way)."""
    rows = []
    everything = np.ones(len(b.y), dtype=bool)
    for c, g in b.table.groups.items():
        size = len(g.names)
        whole = _strength(b, g.codes, size, everything) or 0.0
        inside = [(int(k), b.rows_part == k) for k in np.unique(b.rows_part)]
        each = [
            {"part": k, "strength": num(_strength(b, g.codes, size, at), 4)} for k, at in inside
        ]
        read = [e["strength"] for e in each if e["strength"] is not None]
        row = {
            "column": c, "strength": num(whole, 4),
            "inside_a_part": num(np.median(read), 4) if read else None,
            "parts_read": len(read), "parts": each, "known_before": b.known.get(c),
            "direction": None, "holds": None,
        }  # fmt: skip
        if b.table.kinds[c] == "number" and b.number is not None:
            row["direction"] = _direction(b, c, everything)
            ways = [_direction(b, c, at, len(inside)) for _, at in inside]
            for e, way in zip(each, ways, strict=True):
                e["direction"] = way
            clear = {w["way"] for w in ways if w} - {"not clear"}
            settled = row["direction"] and row["direction"]["way"]
            row["holds"] = (
                "reverses" if len(clear) == 2
                else "same way" if clear and clear == {settled}
                else "not clear"
            )  # fmt: skip
        rows.append(row)
    rows.sort(key=lambda r: -r["strength"])
    return analysis(
        "outcome_relations", f"Which columns go with {b.y.name}, and does it hold?", rows,
        {"kind": "dumbbell", "y": "column", "x": "strength", "x2": "inside_a_part",
         "color": "known_before"},
        len(b.y), skipped=b.table.left_out("number", "category", "date"),
        notes=[EXPLORATORY, "strength is one scale for every column: how far its groups settle "
               "the outcome, corrected for how many groups it has",
               "much weaker inside a part than over all the rows: the column mostly follows what "
               "changes along the file",
               "inside_a_part: the median over the parts where both the column and the outcome "
               "vary (parts_read); a part where either takes one value says nothing",
               "a part's direction is read at 95% for all the parts together (Bonferroni): "
               "reverses only when two parts clearly disagree"],
        **b.about(len(rows)),
    )  # fmt: skip


def _difference_interval(found: dict[str, Any], rest: dict[str, Any]) -> dict[str, Any]:
    """The 95% interval of a group's value minus the rest's, from the two intervals (Newcombe's
    hybrid score for shares; the same square-root sum for means)."""
    p1, l1, u1 = found["value"], found.get("low"), found.get("high")
    p2, l2, u2 = rest["value"], rest.get("low"), rest.get("high")
    if None in (l1, u1, l2, u2):
        return {}
    d = p1 - p2
    return {
        "difference_low": num(d - np.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2)),
        "difference_high": num(d + np.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2)),
    }


def _tables(b: Beside, cells: list[list[np.ndarray]]) -> tuple[np.ndarray, np.ndarray]:
    """The rows of each cell (a mask), and its cases of each class; a last class holds the cases of
    those too rare to be listed."""
    size = np.array([[m.sum() for m in line] for line in cells], dtype=float)
    hits = np.array([[[s[m].sum() for s in b.scores.values()] for m in line] for line in cells])
    if b.kind not in ("number", "two classes"):
        rare = size - hits.sum(axis=2)
        # with no class left out a reader knows there is none, so it hides nothing
        if rare.any():
            hits = np.concatenate([hits, rare[:, :, None]], axis=2)
    return size, hits


def _small(b: Beside, size: np.ndarray, hits: np.ndarray) -> np.ndarray:
    """Which cells of a table (one way, the other way, class) may not show the outcome: those of
    fewer than ``min_cell`` rows, cases or other rows, and only those. A reader may work one out
    from the rest and the whole: that is accepted (spec 4, small groups)."""
    least = b.table.min_cell
    wide = np.broadcast_to(size[:, :, None], hits.shape)
    weak = wide < least
    if b.kind != "number":
        weak = weak | (hits < least) | (wide - hits < least)
    return weak & (wide > 0)


WITHHELD = {"value": None, "low": None, "high": None}


def by_group(b: Beside) -> list[dict]:
    """Every group of every column: its value, its difference from the rest, and the same inside
    each part of the rows. A group held back shows neither its value nor the rest's: the rest and
    the whole would give it back."""
    rows, inside, p_values = [], [], []
    least = b.table.min_cell
    parts = list(np.unique(b.rows_part))
    by: dict[str, dict[str, int]] = {}
    for c, g in b.table.groups.items():
        held_rows = held_groups = 0
        at = [g.codes == i for i in range(len(g.names))]
        # each group over all the rows (first), then inside each part
        cells = [[a, *(a & (b.rows_part == k) for k in parts)] for a in at]
        table = _small(b, *_tables(b, cells))
        for x, (cls, score) in enumerate(b.scores.items()):
            back = table[:, 0, x]
            held_rows = max(
                held_rows, int(sum(a.sum() for a, x in zip(at, back, strict=True) if x))
            )
            held_groups = max(held_groups, int(back.sum()))
            for i, name in enumerate(g.names):
                if at[i].sum() < least:
                    continue
                row = {"column": c, "group": name, "order": i, "class": cls,
                       "known_before": b.known.get(c)}  # fmt: skip
                if back[i]:
                    row.update(_shown(b, score[at[i]], True), rest=None)
                    rows.append(row)
                else:
                    found, rest = b.estimate(score[at[i]]), b.estimate(score[~at[i]])
                    row.update(found, rest=rest["value"])
                    if found["value"] is not None and rest["value"] is not None:
                        row["difference"] = num(found["value"] - rest["value"])
                        row.update(_difference_interval(found, rest))
                        if rest["value"] and b.kind != "number":
                            row["times"] = num(found["value"] / rest["value"], 3)
                        row["p_value"] = _tested(score[at[i]], score[~at[i]], b.kind == "number")
                        p_values.append(row)
                    rows.append(row)
            for j, k in enumerate(parts, 1):
                for i, name in enumerate(g.names):
                    if cells[i][j].sum() >= least:
                        shown = _shown(b, score[cells[i][j]], table[i, j, x])
                        inside.append({"column": c, "group": name, "class": cls, "part": int(k),
                                       **shown})  # fmt: skip
        # the groups whose value is not shown: folded for their rows, or held for their cases.
        # ``unlisted_rows``: the rows of no line (a fold itself too small to list): with them the
        # sizes of the lines of a column make every row
        unlisted = int(sum(a.sum() for a in at if 0 < a.sum() < least))
        by[c] = {"rows": g.small_rows + held_rows, "groups": g.small_groups + held_groups,
                 "folded_rows": g.small_rows, "unlisted_rows": unlisted}  # fmt: skip
    by = {c: v for c, v in by.items() if v["groups"]}
    if p_values:
        adjusted = stats.false_discovery_control([r["p_value"] for r in p_values])
        for r, a in zip(p_values, adjusted, strict=True):
            r["p_adjusted"] = float(a)
    hidden = hid(
        sum(v["rows"] for v in by.values()), sum(v["groups"] for v in by.values()), least, by
    )
    notes = [
        EXPLORATORY,
        INDEPENDENT,
        f"a group of fewer than {least} cases or other rows shows its size, not its value",
    ]
    return [
        analysis(
            "outcome_by_group", f"How does {b.y.name} differ between the groups of each column?",
            rows, {"kind": "dot", "facet": "column", "y": "group", "x": "value", "low": "low",
                   "high": "high", "color": "class", "sort": "order"},
            len(b.y), hidden=hidden, overall=[{"class": c, **b.estimate(s)}
                                              for c, s in b.scores.items()],
            notes=[*notes, "p_adjusted pays for every group compared here (Benjamini-Hochberg)",
                   "difference_low, difference_high: the 95% interval of the group minus the "
                   "rest (Newcombe), not widened for the comparisons"],
            **b.about(len(p_values)),
        ),
        analysis(
            "outcome_by_group_and_part", "Does each difference hold in every part of the rows?",
            inside, {"kind": "line", "facet": "column", "x": "part", "y": "value",
                     "color": "group"},
            len(b.y), hidden=hidden, notes=notes, **b.about(len(inside)),
        ),
    ]  # fmt: skip


def _tested(a: np.ndarray, b: np.ndarray, numeric: bool) -> float:
    if numeric:
        p = stats.ttest_ind(a, b, equal_var=False).pvalue
        return float(p) if np.isfinite(p) else 1.0
    table = [[a.sum(), len(a) - a.sum()], [b.sum(), len(b) - b.sum()]]
    least = min(map(min, stats.contingency.expected_freq(table)))
    if least < 5:
        return float(stats.fisher_exact(table).pvalue)
    return float(stats.chi2_contingency(table, correction=False).pvalue)


# ---- two columns at once -------------------------------------------------------------------------


def two_at_once(b: Beside) -> dict:
    """Every pair of columns: how much more of the outcome the two settle together than each adds
    by itself. ``extra`` near 0: their effects simply add up."""
    rows, tried = [], 0
    for cls, y in {None: b.number}.items() if b.number is not None else b.scores.items():
        total = float(((y - y.mean()) ** 2).sum())
        for (c, g), (d, h) in combinations(b.table.groups.items(), 2):
            tried += 1
            found = _interaction(y, total, g.codes, len(g.names), h.codes, len(h.names))
            if found is not None:
                rows.append({"a": c, "b": d, "class": cls, "extra": num(found[0], 5),
                             "p_value": found[1]})  # fmt: skip
    if rows:
        adjusted = stats.false_discovery_control([r["p_value"] for r in rows])
        for r, p in zip(rows, adjusted, strict=True):
            r["p_adjusted"] = float(p)
        rows.sort(key=lambda r: -r["extra"])
    return analysis(
        "outcome_two_columns", f"Do two columns together say more of {b.y.name} than each alone?",
        rows, {"kind": "heatmap", "x": "a", "y": "b", "color": "extra"}, len(b.y),
        empty="fewer than two columns read in groups to cross" if not tried else
        f"none of the {tried} crossings leaves room to tell their joint effect from noise: every "
        "crossing fills as many cells as the two columns side by side, or the outcome is flat",
        notes=[EXPLORATORY, "extra: the share of the outcome's spread the crossing adds over the "
               "two columns side by side, corrected for how many groups it has"],
        **b.about(len(rows)),
    )  # fmt: skip


def _interaction(
    y: np.ndarray, total: float, a: np.ndarray, ka: int, b: np.ndarray, kb: int
) -> tuple[float, float] | None:
    cell = a * kb + b
    sizes = np.bincount(cell, minlength=ka * kb)
    used = np.flatnonzero(sizes)
    w = sizes[used].astype(float)
    means = np.bincount(cell, weights=y, minlength=ka * kb)[used] / w
    rows = np.zeros((len(used), ka + kb))
    rows[np.arange(len(used)), used // kb] = 1
    rows[np.arange(len(used)), ka + used % kb] = 1
    root = np.sqrt(w)
    fit, _, rank, _ = np.linalg.lstsq(rows * root[:, None], means * root, rcond=None)
    gained = float((w * (means - rows @ fit) ** 2).sum())
    inside = total - float((w * (means - y.mean()) ** 2).sum())
    more, left = len(used) - int(rank), len(y) - len(used)
    if more < 1 or left < 1 or inside <= 0 or total <= 0:
        return None
    noise = inside / left
    p = float(stats.f.sf((gained / more) / noise, more, left))
    return max(0.0, (gained - more * noise) / total), p


def crossed_outcome(b: Beside, a: str, c: str) -> dict:
    """The outcome in each crossing of two columns."""
    question = f"How does {b.y.name} differ across {a} and {c} together?"
    draw = {"kind": "heatmap", "x": "a", "y": "b", "color": "value"}
    key = f"outcome_pair:{a}:{c}"
    unread = [x for x in (a, c) if x not in b.table.groups]
    if unread:
        why = f"{', '.join(unread)} cannot be read in groups"
        return analysis(key, question, [], draw, len(b.y), empty=why, **b.about(0))
    g, h = b.table.groups[a], b.table.groups[c]
    rows, small_rows, small = [], 0, 0
    least = b.table.min_cell
    ways = [[k.codes == i for i in range(len(k.names))] for k in (g, h)]
    everyone = np.ones(len(b.y), dtype=bool)
    cells = [[x & y for y in (everyone, *ways[1])] for x in (everyone, *ways[0])]
    back = _small(b, *_tables(b, cells))
    for i, j in np.ndindex(len(g.names), len(h.names)):
        at = cells[i + 1][j + 1]
        n = int(at.sum())
        if n < least:
            small_rows, small = small_rows + n, small + (n > 0)
            continue
        rows += [{"a": g.names[i], "b": h.names[j], "class": k,
                  **_shown(b, s[at], back[i + 1, j + 1, x])}
                 for x, (k, s) in enumerate(b.scores.items())]  # fmt: skip
    return analysis(
        key, question, rows, draw, len(b.y), hidden=hid(small_rows, small, b.table.min_cell),
        notes=[EXPLORATORY], columns=[a, c], **b.about(len(rows)),
    )  # fmt: skip


# ---- how far a plain model gets ------------------------------------------------------------------


def plain_model(b: Beside, ordered: bool) -> dict:
    """A linear model on the columns not known to come after the outcome, beside a guess that reads
    no column, on folds it did not learn from: later rows when the file is in time order, else whole
    units where one has several rows."""
    from sklearn.compose import make_column_transformer
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.metrics import (
        accuracy_score,
        average_precision_score,
        balanced_accuracy_score,
        mean_absolute_error,
        r2_score,
        roc_auc_score,
    )
    from sklearn.model_selection import (
        GroupKFold,
        KFold,
        StratifiedGroupKFold,
        StratifiedKFold,
        TimeSeriesSplit,
    )
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    t = b.table
    numbers = [c for c in t.of("number") if b.known.get(c) is not False]
    kinds = [c for c in t.of("category") if b.known.get(c) is not False]
    question = f"How far does a plain model get at {b.y.name}, against a guess?"
    draw = {"kind": "dot", "x": "fold", "y": "model", "y2": "guess", "facet": "measure"}
    score = b.number if b.number is not None else b.y.astype(str).to_numpy()
    unit = whole_units(t.after, [c for c in t.after.columns if t.roles.get(c) == "unit"])
    groups = None if unit is None or ordered else unit[1]
    why = None
    if not numbers and not kinds:
        why = "no column is left to learn from"
    elif len(score) < 10:
        why = f"{len(score)} rows: five folds cannot each keep rows aside"
    elif groups is not None and len(np.unique(groups)) < 5:
        why = f"fewer than five values of {unit[0]}: five folds cannot each keep whole ones aside"
    if why:
        return analysis("plain_model", question, [], draw, len(b.y), empty=why, **b.about(0))
    caution = (
        [f"on {len(score):,} rows each fold scores about {len(score) // 5:,}: a score swings "
         "widely from fold to fold, read the spread before the mean"]
        if len(score) < 50 * t.min_cell else []
    )  # fmt: skip
    two, many = b.kind == "two classes", b.kind == "classes"
    x = t.after[[*numbers, *kinds]].copy()
    for c in numbers:
        x[c] = x[c].astype(float)
    for c in kinds:
        x[c] = x[c].astype("string").fillna("(missing)").astype(object)
    prepare = make_column_transformer(
        (make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True),
                       StandardScaler()), numbers),
        (OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=t.min_cell), kinds),
    )  # fmt: skip
    model = make_pipeline(prepare, LogisticRegression(max_iter=1000) if two or many else Ridge())
    if unit is not None:
        caution += [f"rows of one {unit[0]} are both learnt from and scored: a score can look "
                    "better than on new ones"] if ordered else [unit[2]] if unit[2] else []
    folds = (TimeSeriesSplit(5) if ordered
             else StratifiedGroupKFold(5, shuffle=True, random_state=0)
             if groups is not None and (two or many)
             else GroupKFold(5, shuffle=True, random_state=0) if groups is not None
             else StratifiedKFold(5, shuffle=True, random_state=0) if two or many
             else KFold(5, shuffle=True, random_state=0))  # fmt: skip
    rows = []
    for k, (learn, held) in enumerate(folds.split(x, score, groups), 1):
        y, seen = score[held], score[learn]
        few = (
            min(y.sum(), len(y) - y.sum(), seen.sum(), len(seen) - seen.sum()) < t.min_cell
            if two
            else many
            and (pd.Series(seen).nunique() < 2 or pd.Series(seen).value_counts().min() < t.min_cell)
        )
        if few:
            rows.append({"fold": k, "measure": "roc_auc", "model": None, "guess": 0.5,
                         "few_cases": f"fewer than {t.min_cell}"})  # fmt: skip
            continue
        model.fit(x.iloc[learn], seen)
        if two:
            said = model.predict_proba(x.iloc[held])[:, 1]
            found = {
                "roc_auc": (roc_auc_score(y, said), 0.5),
                "average_precision": (average_precision_score(y, said), y.mean()),
            }
        elif many:
            said = model.predict(x.iloc[held])
            common = float((y == pd.Series(seen).mode()[0]).mean())
            found = {"accuracy": (accuracy_score(y, said), common),
                     "balanced_accuracy": (balanced_accuracy_score(y, said),
                                           1 / len(np.unique(y)))}  # fmt: skip
        else:
            said, guess = model.predict(x.iloc[held]), np.full(len(y), seen.mean())
            found = {"r2": (r2_score(y, said), r2_score(y, guess)),
                     "mean_absolute_error": (mean_absolute_error(y, said),
                                             mean_absolute_error(y, guess))}  # fmt: skip
        rows += [{"fold": k, "measure": m, "model": num(v[0], 4), "guess": num(v[1], 4),
                  "n": len(y)} for m, v in found.items()]  # fmt: skip
    return analysis(
        "plain_model", question, rows, draw, len(b.y), columns=[*numbers, *kinds],
        left_out=[c for c, k in b.known.items() if k is False],
        folds="later rows" if ordered else "rows drawn at random" if groups is None
        else f"whole values of {unit[0]} drawn at random",
        notes=[EXPLORATORY, "a reference for what the columns hold, not a model to use",
               *caution],
        **b.about(len(rows)),
    )  # fmt: skip


#: a wide table holds tens of thousands of groups that differ: the strongest are listed, each read
#: again on bootstrap draws, and the others counted
SUBGROUPS = mining.MiningParams(shown=50)


def subgroups(b: Beside) -> dict:
    """Groups of rows, one condition or two on different columns, where the outcome differs from
    the rest (``mining.subgroups``). Exploratory: every group tested is counted in
    ``comparisons``, and ``p_adjusted`` pays for all of them (Benjamini-Hochberg). An outcome of
    several classes is read one class at a time, each against the others."""
    least = b.table.min_cell
    columns = [c for c in b.table.groups if b.table.kinds[c] in ("number", "category")]
    frame = b.table.after[columns]
    if b.kind in ("number", "ordered"):
        targets = {None: (b.y.astype(float), None)}
    else:
        targets = {c: (pd.Series(np.where(s > 0, "yes", "no")), "yes")
                   for c, s in b.scores.items()}  # fmt: skip
    rows, tests, differ = [], 0, 0
    # the groups are read from the columns alone: made once, tested for each class
    candidates = mining.Groups(frame, columns, least, SUBGROUPS)
    at = {key: g for g, key in enumerate(candidates.keys)}
    for cls, (target, positive) in targets.items():
        found = mining.subgroups(frame, columns, target, positive=positive, min_cell=least,
                                 q=0.05, p=SUBGROUPS, seed=0, searches=len(targets),
                                 candidates=candidates)  # fmt: skip
        tests += found["tests"]
        differ += found["found"]
        y = target.to_numpy(dtype=float) if positive is None else (target == "yes").to_numpy()
        for g in found["subgroups"]:
            inside = candidates.mask(at[tuple(g["where"].items())])
            value = b.estimate(y[inside].astype(float))
            rest = b.estimate(y[~inside].astype(float))
            low_high = g.get("difference_interval") or [None, None]
            row = {"where": g["where"], "class": cls, "rows": g["rows"], **value,
                   "rest": rest["value"], "wracc": g["wracc"], "p_value": g["p_value"],
                   "p_adjusted": g["p_adjusted"], "stability": g.get("stability"),
                   "known_before": _known(b, list(g["where"]))}  # fmt: skip
            if value["value"] is not None and rest["value"] is not None:
                row["difference"] = num(value["value"] - rest["value"])
                row["difference_low"], row["difference_high"] = low_high
            else:  # a group of few cases shows its size, not its value
                row.update(value=None, low=None, high=None, rest=None,
                           few_cases=f"fewer than {least}")  # fmt: skip
            rows.append(row)
    rows.sort(key=lambda r: -abs(r["wracc"]))
    return analysis(
        "outcome_subgroups", f"Which groups of rows differ in {b.y.name} from the rest?", rows,
        {"kind": "dot", "y": "where", "x": "value", "low": "low", "high": "high",
         "color": "class"},
        len(b.y), empty=f"none of the {tests:,} groups tested differs once they are all paid for",
        adjusted="Benjamini-Hochberg over every group tested, at 0.05",
        notes=[EXPLORATORY, INDEPENDENT,
               f"{tests:,} groups tested: each value of a column, and each pair of values of two "
               f"columns, holding at least {least} rows; a number is read in quarters",
               f"p_adjusted pays for every group tested; {differ:,} are under 0.05 and the "
               f"{len(rows):,} strongest are listed",
               f"stability, difference_low, difference_high: read on {SUBGROUPS.resamples} "
               "bootstrap draws; the share of draws where the difference keeps its sign, and its "
               "2.5% and 97.5%"],
        differ=differ,
        **b.about(tests),
    )  # fmt: skip


def _known(b: Beside, columns: list[str]) -> bool | None:
    """Known before the outcome when every column is; not when one is not; else unsaid."""
    said = [b.known.get(c) for c in columns]
    if False in said:
        return False
    return True if said and all(said) else None


def everything(b: Beside, ordered: bool) -> list[dict]:
    if b.kind == "date" or b.y.nunique() < 2:
        why = "the outcome is a date" if b.kind == "date" else "the outcome takes a single value"
        return [analysis("outcome_relations", f"Which columns go with {b.y.name}?", [],
                         {"kind": "dumbbell"}, len(b.y), empty=why, **b.about(0))]  # fmt: skip
    out: list[dict] = []
    for f, args in ((shape, ()), (along_the_rows, ()), (along_time, ()), (relations, ()),
                    (by_group, ()), (subgroups, ()), (two_at_once, ()),
                    (plain_model, (ordered,))):  # fmt: skip
        try:
            made = f(b, *args)
        except Exception as error:  # noqa: BLE001 - one analysis failing leaves the rest
            made = failed(f"outcome_{f.__name__}", f"{f.__name__} of {b.y.name}", error)
        if b.y.nunique() > SUBGROUPS.levels_max and b.kind == "classes" and f is not shape:
            for a in made if isinstance(made, list) else [made]:
                a["notes"] = [*a["notes"], f"a class read on its own is one of the {len(b.scores)} "
                              f"commonest of the {b.y.nunique():,} that {b.y.name} holds"]
        out += made if isinstance(made, list) else [{**made, **b.about(0)} if "failed" in made
                                                    else made]  # fmt: skip
    return out
