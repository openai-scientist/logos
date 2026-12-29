"""A second computation of an estimate, written apart from the harness that made it:
``python recount.py [clean table] [run ...]`` (the one in the package when none is named).

A run done again by the same code repeats that code's mistake. This file reads the clean table and
the locked plan (``protocols/``) and codes them itself: which rows each filter keeps, which cells
hold the class counted, the columns held equal. It sets what it finds beside the frozen result
(``results/``) before that is read, and every package carries it. Two answers agree when the
estimate, the middle of the interval and its standard error differ by less than ``CLOSE`` of that
standard error.

- ``match``: the numbers are the same;
- ``mismatch``: they are not, with both: the result cannot be used until the reason is found;
- ``unproven``: only the rows were counted, with why. Models that learn, blank cells drawn at
  random and an estimator written for the study are not computed a second time here.

It imports NumPy, pandas and SciPy, and nothing of the platform."""

from __future__ import annotations

import base64
import itertools
import json
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

CLOSE = 1e-3
#: the multiplications a check may take (seconds, as it runs beside the platform's own work): a
#: larger model is not computed again, and units too many to leave out one at a time leave the
#: estimate alone to compare
WORK = 2e10
SPLINES = (
    "each number with ten values or more as a restricted cubic spline, knots at its 5th, 35th, "
    "65th and 95th percentiles"
)
#: what this file computes, by the words a run says its interval with
#: how the method of a study's own estimator is named
WRITTEN = "The estimator written"
INTERVALS = {
    "by Agresti and Caffo's method (a success and a failure more on each side)": "shares",
    "by Student's method (pooled spread), the wider of Student's and Welch's intervals": "means",
    "by Welch's method (unequal spreads), the wider of Welch's and Student's intervals": "means",
    "from the spread over the rows, t interval": "means",
    "by Agresti and Coull's method (two successes and two failures more)": "share",
    "from heteroscedasticity-robust (HC3) standard errors": "line",
    "from heteroscedasticity-robust (HC3) standard errors or from one spread for all rows, the "
    "wider": "line wider",
    "from heteroscedasticity-robust (HC3) standard errors, a success and a failure more on each "
    "side": "line more",
    "by the delta method on the model's covariance": "odds",
    "by the delta method on the model's covariance, a success and a failure more on each side":
        "odds more",
    "over each group's units, leaving one unit out at a time (CV3), t interval": "units",
    "over the units, leaving one unit out at a time (CV3), t interval": "units",
    "over the units of each kind (CV3, several ways), t interval": "units",
    "over the rows as they were drawn, each stratum by itself (design-based), t interval": "drawn",
    "over the units as they were drawn, each stratum by itself (design-based), t interval": "drawn",
}
WEIGHTED = "each row weighted by "
STRAIGHT = "each number as a straight line"
MODELS = (
    "Difference of the two means or shares",
    "Mean or share over the rows",
    *(
        f"{kind} on {on}{more}"
        for on in ("the group and the adjusted columns", "the amount",
                   "the amount and the adjusted columns")
        for kind, more in (("Linear regression", ""), (
            "Logistic regression", ", standardized over the rows (g-computation)"))
    ),  # fmt: skip
    SPLINES,
    "a level each for a category",
)


class Apart(Exception):  # noqa: N818 - a reason, not an error
    """Something this file does not compute."""


def blank(cell: Any) -> bool:
    return cell is None or cell is pd.NA or cell is pd.NaT or cell != cell


def named(cell: Any) -> Any:
    """A cell that names a unit: spaces at the edges of a text are no part of the name."""
    return (cell.strip() or None) if isinstance(cell, str) else cell


def by_value(column: pd.Series, keeps: Any) -> np.ndarray:
    """``keeps`` asked once of each distinct value."""
    answer: dict[Any, bool] = {}
    out = []
    for cell in column.tolist():
        if cell not in answer:
            answer[cell] = bool(keeps(cell))
        out.append(answer[cell])
    return np.array(out, dtype=bool)


def kept(cell: Any, f: dict[str, Any]) -> bool:
    op, value = f["op"], f.get("value")
    if blank(cell):
        return op == "is_missing"
    if op in ("in", "=="):
        return any(counted(cell, v) for v in (value if op == "in" else [value]))
    if op in ("not_in", "!="):
        return not any(counted(cell, v) for v in (value if op == "not_in" else [value]))
    if op == "is_missing":
        return False
    try:  # a size may be stored as text; a word is none
        cell = float(cell)
    except ValueError:
        return False
    return {"<": cell < float(value), "<=": cell <= float(value), ">": cell > float(value),
            ">=": cell >= float(value)}[op]  # fmt: skip


def side_of(table: pd.DataFrame, filters: list[dict[str, Any]]) -> np.ndarray:
    keep = np.ones(len(table), dtype=bool)
    for f in filters:
        keep &= by_value(table[f["column"]], lambda cell, f=f: kept(cell, f))
    return keep


def counted(cell: Any, named: Any) -> bool:
    """Whether a cell is the class counted, a number or a day read as what it is."""
    if blank(cell) or named is None:
        return False
    try:
        if isinstance(cell, pd.Timestamp):
            return cell == pd.Timestamp(str(named), tz=cell.tz)
        if not isinstance(cell, str):
            whole = str(named).strip().lstrip("+-").isdigit()
            return bool(cell == (int(named) if whole else float(named)))
    except (TypeError, ValueError):
        pass
    return str(cell).strip() == str(named).strip()


def outcome(table: pd.DataFrame, plan: dict[str, Any]) -> np.ndarray:
    column = table[plan["decisions"].get("outcome") or plan["data"]["outcome"]]
    if plan["data"]["outcome_kind"] != "binary":
        return pd.to_numeric(column, errors="coerce").to_numpy(dtype=float, na_value=np.nan)
    known = ~by_value(column, blank)
    hit = by_value(column, lambda cell: counted(cell, plan["data"]["positive_class"]))
    return np.where(known, hit.astype(float), np.nan)


def held(table: pd.DataFrame, straight: bool) -> np.ndarray:
    """The columns held equal: a level each for words, for a number a curve (the natural cubic
    spline in Hastie's form, which spans what the harness's does) unless ``straight``."""
    out = [np.ones(len(table))]
    for name in table:
        column = table[name]
        words = pd.api.types.is_bool_dtype(column) or not pd.api.types.is_numeric_dtype(column)
        if pd.api.types.is_datetime64_any_dtype(column):
            raise Apart(f"{name} is a date held equal")
        if words:
            text = np.array([str(c) for c in column.tolist()])
            levels = sorted(set(text))
            if len(levels) >= 10 and all(re.match(r"\s*\d+[-/.:]\d+", v) for v in levels):
                raise Apart(f"{name} is a date held equal")
            out += [(text == v).astype(float) for v in levels[1:]]
            continue
        x = column.to_numpy(dtype=float)
        k = np.unique(np.quantile(x, [0.05, 0.35, 0.65, 0.95]))
        scale = x.std() or 1.0
        out.append((x - x.mean()) / scale)
        if not straight and len(np.unique(x)) >= 10 and len(k) == 4:
            def bend(j: int, x=x, k=k) -> np.ndarray:
                last = np.maximum(x - k[3], 0) ** 3
                return (np.maximum(x - k[j], 0) ** 3 - last) / (k[3] - k[j])

            for j in (0, 1):
                curve = bend(j) - bend(2)
                out.append(curve / (curve.std() or 1.0))
    return np.column_stack(out)


def dealt(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The rows, and beside them a success and a failure more on each side, dealt over its rows."""
    side = x[:, 0] == 1
    part = np.where(side, 1 / side.sum(), 1 / (~side).sum())
    return (np.vstack([x, x, x]), np.concatenate([y, np.ones(len(y)), np.zeros(len(y))]),
            np.concatenate([np.ones(len(y)), part, part]))  # fmt: skip


def line(x: np.ndarray, y: np.ndarray, kind: str = "line"):
    """The group's coefficient (the first column) by least squares, its HC3 error and the middle
    of its interval: the coefficient, or the one with a success and a failure more on each side."""
    q, _, _ = np.linalg.svd(x, full_matrices=False)
    s = np.linalg.svd(x, compute_uv=False)
    leverage = (q[:, s > 1e-9 * s[0]] ** 2).sum(axis=1)
    x, y = x[leverage < 1 - 1e-8], y[leverage < 1 - 1e-8]
    inverse = np.linalg.pinv(x, rcond=1e-9)
    beta = inverse @ y
    apart = (y - x @ beta) / (1 - np.einsum("ij,ji->i", x, inverse))
    df = len(y) - np.linalg.matrix_rank(x, tol=1e-9 * np.linalg.norm(x, 2))
    middle, se = float(beta[0]), float(np.sqrt(((inverse[0] * apart) ** 2).sum()))
    if kind == "line wider":
        one = ((y - x @ beta) ** 2).sum() / df * (inverse[0] ** 2).sum()
        se = max(se, float(np.sqrt(one)))
    if kind == "line more":
        every, told, times = dealt(x, y)
        root = np.sqrt(times)[:, None]
        inverse = np.linalg.pinv(every * root, rcond=1e-9) * root.T
        there = inverse @ told
        # the leverage of one copy of a row, whatever the times it counts
        copy = np.einsum("ij,ji->i", every, inverse) / times
        off = (told - every @ there) / (1 - copy)
        middle, se = float(there[0]), float(np.sqrt((inverse[0] ** 2 / times * off**2).sum()))
    return float(beta[0]), se, df, middle


def newton(x: np.ndarray, y: np.ndarray, times: np.ndarray) -> np.ndarray:
    """The logistic regression by Newton's steps, each row counted ``times``."""
    beta = np.zeros(x.shape[1])
    fits = lambda at: float(times @ (y * (x @ at) - np.logaddexp(0, x @ at)))  # noqa: E731
    for _ in range(100):
        p = 1 / (1 + np.exp(-x @ beta))
        step = np.linalg.solve((x.T * (times * p * (1 - p))) @ x, x.T @ (times * (y - p)))
        for _ in range(40):  # a step past the top of the curve is halved
            if fits(beta + step) >= fits(beta) - 1e-9:
                break
            step = step / 2
        gain = fits(beta + step) - fits(beta)
        beta += step
        # a side with no event has no last answer: its share nears zero, and nothing more is gained
        if np.abs(step).max() < 1e-10 or abs(gain) < 1e-11 * len(y):
            break
    else:
        raise Apart("the logistic regression did not settle here")
    return beta


def odds(x: np.ndarray, y: np.ndarray, amount: bool, more: bool = False,
         weight: np.ndarray | None = None):  # fmt: skip
    """The mean change of the share when every row is put in one group and then in the other, or
    has half a step more and half a step less, by a logistic regression; its error, and the middle
    of its interval (``more``: from the rows with a success and a failure more on each side)."""
    u, s, _ = np.linalg.svd(x[:, 1:], full_matrices=False)
    x = np.column_stack([x[:, 0], u[:, s > 1e-9 * s[0]] * np.sqrt(len(x))])
    weight = np.ones(len(y)) if weight is None else weight / weight.mean()
    one, none = x.copy(), x.copy()
    one[:, 0], none[:, 0] = (x[:, 0] + 0.5, x[:, 0] - 0.5) if amount else (1, 0)

    def change(beta):
        pa, pb = 1 / (1 + np.exp(-one @ beta)), 1 / (1 + np.exp(-none @ beta))
        slope = (one * (pa * (1 - pa))[:, None] - none * (pb * (1 - pb))[:, None]).mean(axis=0)
        return pa - pb, slope

    first = newton(x, y, weight)
    estimate = float(change(first)[0] @ weight / weight.sum())
    every, told, times = dealt(x, y) if more else (x, y, weight)
    beta = newton(every, told, times) if more else first
    p = 1 / (1 + np.exp(-every @ beta))
    spread = np.linalg.inv((every.T * (times * p * (1 - p))) @ every)
    each, slope = change(beta)
    se = np.sqrt(slope @ spread @ slope + each.var(ddof=1) / len(y))
    middle = float(each.mean()) if more else estimate
    return estimate, float(se), len(y) - x.shape[1], middle


def means(a: np.ndarray, b: np.ndarray, alpha: float) -> tuple[float, float, float]:
    """Welch's interval or Student's, whichever is wider."""
    na, nb = len(a), len(b)
    va, vb = a.var(ddof=1), b.var(ddof=1)
    welch = np.sqrt(va / na + vb / nb)
    df = (va / na + vb / nb) ** 2 / ((va / na) ** 2 / (na - 1) + (vb / nb) ** 2 / (nb - 1))
    student = np.sqrt(((na - 1) * va + (nb - 1) * vb) / (na + nb - 2) * (1 / na + 1 / nb))
    at = 1 - alpha / 2
    wider = stats.t.ppf(at, na + nb - 2) * student > stats.t.ppf(at, df) * welch
    return (float(a.mean() - b.mean()),
            *((float(student), na + nb - 2) if wider else (float(welch), float(df))))  # fmt: skip


def units_out(x: np.ndarray, y: np.ndarray, names: np.ndarray, side: np.ndarray | None):
    """The spread of the estimate when each unit is left out in turn, on each side by itself where
    no unit is on both: {side, or None: its variance}."""
    first = lambda rows: float(np.linalg.lstsq(x[rows], y[rows], rcond=None)[0][0])  # noqa: E731
    whole = first(np.ones(len(y), dtype=bool))
    each = np.unique(names)
    moved = np.array([(first(names != u) - whole) ** 2 for u in each])
    share = None if side is None else np.array([side[names == u].mean() for u in each])
    if share is None or ((share > 0) & (share < 1)).any():
        return {None: (len(each) - 1) / len(each) * moved.sum()}
    parts = {s: moved[share == s] for s in (1, 0)}
    return {s: (len(m) - 1) / len(m) * m.sum() for s, m in parts.items()}


def few(y: np.ndarray, sides: dict[Any, np.ndarray], weight: np.ndarray):
    """The sides with fewer than five rows of an outcome, with a success and a failure more:
    {side: (how far its share moves, its variance)}."""
    out = {}
    for s, rows in sides.items():
        if min(y[rows].sum(), (1 - y[rows]).sum()) < 5:
            w = weight[rows]
            n = w.sum() ** 2 / (w * w).sum()
            hits = n * np.average(y[rows], weights=w)
            p = (hits + 1) / (n + 2)
            out[s] = p - hits / n, p * (1 - p) / (n + 2)
    return out


def several(x: np.ndarray, y: np.ndarray, kinds: list[np.ndarray], side: np.ndarray | None,
            binary: bool) -> tuple[float, float]:  # fmt: skip
    """(standard error, move of the middle) over the units; of units that cross, over each kind
    less what two of them share, never less than over one."""
    every, shift = [], 0.0
    for names in kinds:
        found = units_out(x, y, names, side)
        if binary and None not in found:
            thin = few(y, {1: side == 1, 0: side == 0}, np.ones(len(y)))
            found = {s: max(v, thin[s][1]) if s in thin else v for s, v in found.items()}
            shift = sum(at if s else -at for s, (at, _) in thin.items())
        every.append(sum(found.values()))
    total = sum(every)
    for k in range(2, len(kinds) + 1):
        for some in itertools.combinations(kinds, k):
            both = np.array(["|".join(map(str, r)) for r in zip(*some, strict=True)])
            total += (-1) ** (k + 1) * units_out(x, y, both, None)[None]
    return float(np.sqrt(max(total, *every))), shift


def as_drawn(
    x: np.ndarray, y: np.ndarray, names: np.ndarray | None, side: np.ndarray | None,
    weight: np.ndarray, stratum: np.ndarray, binary: bool,
) -> tuple[float, float]:  # fmt: skip
    """The same from how the rows were drawn: weighted, the units compared inside each stratum."""
    root = np.sqrt(weight)
    first = lambda rows: float(  # noqa: E731
        np.linalg.lstsq(x[rows] * root[rows][:, None], y[rows] * root[rows], rcond=None)[0][0]
    )
    names = np.arange(len(y)) if names is None else names
    every = np.unique(names)
    held = {u: set(stratum[names == u]) for u in every}
    of = np.array([min(held[u]) if max(map(len, held.values())) == 1 else 0 for u in every])
    moved = np.array([first(names != u) for u in every])
    whole, total = first(np.ones(len(y), dtype=bool)), 0.0
    for h in set(of):
        m = moved[of == h]
        total += ((m - whole) ** 2).sum() if len(m) == 1 else len(m) * m.var(ddof=1)
    g, shift = len(every), 0.0
    total *= ((g - 1) / g) ** 2
    if binary:
        sides = {1: np.ones(len(y), dtype=bool)} if side is None else {1: side == 1, 0: side == 0}
        thin = few(y, sides, weight)
        total = max(total, sum(v for _, v in thin.values()))
        shift = sum(at if s else -at for s, (at, _) in thin.items())
    return float(np.sqrt(total)), shift


def joined(columns: list[np.ndarray]) -> np.ndarray:
    """The rows that share an id of any kind, or are joined through others (a walk over them)."""
    holds: dict[Any, list[int]] = {}
    for k, column in enumerate(columns):
        for i, cell in enumerate(column):
            if not blank(cell):
                holds.setdefault((k, cell), []).append(i)
    out = np.full(len(columns[0]), -1)
    for start in range(len(out)):
        if out[start] >= 0:
            continue
        out[start], waiting = start, [start]
        while waiting:
            i = waiting.pop()
            for k, column in enumerate(columns):
                for j in holds.pop((k, column[i]), []) if not blank(column[i]) else []:
                    if out[j] < 0:
                        out[j] = start
                        waiting.append(j)
    return out


def units_of(table: pd.DataFrame, plan: dict[str, Any], drawn: dict[str, Any] | None):
    """The units the rows repeat: of units inside each other the one that holds the others, else
    each kind, the one with the fewest first. A blank id is a unit of its own row."""
    columns = [
        np.array([named(cell) for cell in table[c]], dtype=object)
        for c in (plan.get("validation") or {}).get("group_by") or [] if c in table
    ]  # fmt: skip
    if (plan.get("validation") or {}).get("group_together") and len(columns) > 1:
        ids = np.empty(len(table), dtype=object)
        ids[:] = [None if any(map(blank, one)) else one for one in zip(*columns, strict=True)]
        columns = [ids]  # they name one unit together
    if drawn and drawn["cluster"]:
        inside = [table[c].tolist() for c in [*drawn["stratum"], *drawn["cluster"]]]
        empty = [table[c].tolist() for c in drawn["cluster"]]
        clusters = np.empty(len(table), dtype=object)
        clusters[:] = [
            None if any(blank(c) for c in ids) else tuple("" if blank(c) else c for c in named)
            for named, ids in zip(zip(*inside, strict=True), zip(*empty, strict=True), strict=True)
        ]
        columns.append(clusters)
    if not columns:
        return []
    whole = joined(columns)
    for column in columns:
        seen: dict[int, set] = {}
        for u, cell in zip(whole, column, strict=True):
            if not blank(cell):
                seen.setdefault(u, set()).add(cell)
        if seen and all(len(ids) == 1 for ids in seen.values()):
            return [whole] if len(set(whole)) < len(whole) else []
    kinds = [joined([column]) for column in columns]
    kinds = [k for k in kinds if len(set(k)) < len(k)]
    return sorted(kinds, key=lambda k: len(set(k)))


def drawing(plan: dict[str, Any]) -> dict[str, Any] | None:
    """The weight, the strata and the clusters the data handed on with the plan."""
    rules = {c["kind"]: c for c in (plan.get("data") or {}).get("constraints") or []}
    weight = ((rules.get("weights") or {}).get("columns") or [None])[0]
    design = (rules.get("survey_design") or {}).get("value") or {}
    out = {"weight": weight, **{k: design.get(k) or [] for k in ("stratum", "cluster")}}
    return out if any(out.values()) else None


def rows_read(table: pd.DataFrame, plan: dict[str, Any]):
    """The outcome, the group or the amount in steps (None: a description), the unit and the held
    columns of the rows the estimate is made on."""
    y, d = outcome(table, plan), plan["decisions"]
    keep, a = ~np.isnan(y), None
    adjust = plan.get("adjust_for") or []
    blanks = plan.get("missing") or {}
    if d.get("groups"):
        a, b = side_of(table, d["groups"]["a"]), side_of(table, d["groups"]["b"])
        keep &= a | b
    elif amount := d.get("exposure"):
        column = table[amount["column"]]
        if not pd.api.types.is_numeric_dtype(column):
            raise Apart(f"{amount['column']} is not stored as a number")
        a = column.to_numpy(dtype=float, na_value=np.nan) / float(amount.get("step") or 1)
        keep &= np.isfinite(a)
    elif plan["question_type"] == "compare_groups":
        raise Apart("the plan names no two groups and no amount")
    more = table[adjust]
    if adjust and blanks.get("primary") == "multiple_imputation":
        pass
    elif adjust and blanks.get("complete") is None and blanks.get("primary") != "complete_case":
        # a plan locked before the full rows were counted: the median, or a level for blanks
        more = pd.DataFrame({
            c: more[c].fillna(more[c][keep].median())
            if pd.api.types.is_numeric_dtype(more[c]) and not pd.api.types.is_bool_dtype(more[c])
            else more[c].astype(object).where(more[c].notna(), "(missing)") for c in more
        })  # fmt: skip
    elif adjust:
        keep &= more.notna().all(axis=1).to_numpy()
    drawn, design = drawing(plan), {}
    if drawn:
        weight = np.ones(len(table))
        if drawn["weight"]:
            weight = pd.to_numeric(table[drawn["weight"]], errors="coerce")
            weight = weight.to_numpy(dtype=float, na_value=np.nan)
        keep &= weight > 0
        columns = [table[c].tolist() for c in drawn["stratum"]]
        cells = [tuple("" if blank(c) else c for c in r) for r in zip(*columns, strict=True)]
        number = {s: i for i, s in enumerate(dict.fromkeys(cells))}
        stratum = np.array([number[c] for c in cells]) if cells else np.zeros(len(table), dtype=int)
        design = {"weight": weight[keep], "stratum": stratum[keep]}
    kinds = [k[keep] for k in units_of(table, plan, drawn)]
    return y[keep], None if a is None else a[keep], kinds, more[keep], design


def _unweighted(plan: dict[str, Any]) -> dict[str, Any]:
    rules = [c for c in plan["data"].get("constraints") or []
             if c["kind"] not in ("weights", "survey_design")]  # fmt: skip
    return {**plan, "data": {**plan["data"], "constraints": rules}}


def compute(table: pd.DataFrame, plan: dict[str, Any], method: str) -> dict[str, Any]:
    """This file's own answer, with ``why`` where it stops at the rows."""
    try:
        written = method.startswith(WRITTEN)  # it is given no weights
        y, a, kinds, more, drawn = rows_read(table, _unweighted(plan) if written else plan)
    except Apart as why:
        return {"why": str(why)}
    amount = a is not None and a.dtype != bool
    out: dict[str, Any] = {"rows": len(y), "units": len(set(kinds[0])) if kinds else None}
    if a is not None and not amount:
        out |= {"rows_a": int(a.sum()), "rows_b": int((~a).sum())}
    model, _, how = method.partition("; interval ")
    try:
        told = "of these left out, as the others already tell them"
        # with few rows the plan's rule reads straight lines, and a linear model of the shares
        fewer = " in place of the logistic one (fewer than "
        strange = [
            p
            for p in model.split("; ")
            if p.split(fewer)[0] not in MODELS and not p.endswith(told) and STRAIGHT not in p
            and not p.startswith(WEIGHTED)
        ]
        if "blank cells" in how:
            raise Apart("the blank cells were drawn at random")
        if how not in INTERVALS or strange:
            raise Apart(f"this file does not compute it: {'; '.join(strange) or how or method}")
        kind = INTERVALS[how]
        alpha = float(plan.get("alpha") or 0.05)
        side = None if a is None else a - a.mean() if amount else a.astype(float)
        binary = plan["data"]["outcome_kind"] == "binary"
        logistic, shift = model.startswith("Logistic"), 0.0
        if a is None:
            x = np.ones((len(y), 1))
            se = y.std(ddof=1) / np.sqrt(len(y))
            found = (y.mean(), se, len(y) - 1, y.mean())
        elif len(more.columns) or amount:
            x = np.column_stack([side, held(more, STRAIGHT in model)])
            if 10 * len(y) * x.shape[1] ** 2 > WORK:
                raise Apart(f"{x.shape[1]:,} columns on {len(y):,} rows are too many for it")
            weight = drawn.get("weight")
            found = (
                odds(x, y, amount, kind == "odds more", weight) if logistic
                else (0.0, 0.0, 0, 0.0) if drawn else line(x, y, kind)
            )  # fmt: skip
        else:
            x = np.column_stack([side, np.ones(len(y))])
            found = means(y[a], y[~a], alpha)
            found = (*found, found[0])
        out["estimate"], out["se"], out["df"], out["middle"] = map(float, found)
        if kind in ("shares", "share"):
            one = 1 if kind == "shares" else 2
            sides = [y] if a is None else [y[a], y[~a]]
            n = np.array([len(s) for s in sides]) + 2 * one
            p = (np.array([s.sum() for s in sides]) + one) / n
            out["middle"] = float(p[0] - p[1]) if kind == "shares" else float(p[0])
            out["se"] = float(np.sqrt((p * (1 - p) / n).sum()))
        elif drawn:
            root = np.sqrt(drawn["weight"])
            if not logistic:
                beta = np.linalg.lstsq(x * root[:, None], y * root, rcond=None)[0]
                out["estimate"] = float(beta[0])
            out["se"] = out["df"] = None
            work = (out["units"] or len(y)) * len(y) * x.shape[1] ** 2
            if work <= WORK and not logistic and kind == "drawn":
                names = kinds[0] if kinds else None
                out["se"], shift = as_drawn(
                    x, y, names, None if amount else side, drawn["weight"], drawn["stratum"],
                    binary and not amount,
                )  # fmt: skip
            out["middle"] = out["estimate"] + shift
        elif kind == "units":
            out["se"] = out["df"] = None
            work = sum(len(set(k)) for k in kinds) * len(y) * x.shape[1] ** 2
            if len(kinds) > 1:  # two kinds together may be as many as the rows
                work += len(y) ** 2 * x.shape[1] ** 2
            if work <= WORK and not logistic:
                at = None if amount or a is None else a.astype(float)
                out["se"], shift = several(x, y, kinds, at, binary)
            out["middle"] = out["estimate"] + shift
    except Apart as why:
        out["why"] = str(why)
    except np.linalg.LinAlgError:
        out["why"] = "its own equations have no single answer on these rows"
    return out


def shares(table: pd.DataFrame, plan: dict[str, Any], result: dict[str, Any]) -> dict[str, Any]:
    """Of a model's scores, what can be counted: the share of the class they are read on."""
    out: dict[str, Any] = {"state": "unproven", "why": "a model's scores are not computed again"}
    said = next((a for a in result.get("arms") or [] if a["metric"] == "prevalence"), None)
    folds, sealed = plan["validation"], result["part"] == "sealed"
    k = 1 if sealed else int(folds.get("folds") or 0)
    # folds of whole units or in time hold shares only the split itself could give again
    dealt_out = folds["scheme"] == "repeated_kfold" and not folds.get("group_by")
    if said is None or plan["question_type"] == "forecast" or not (sealed or dealt_out):
        return out
    if not sealed and said["folds"] != k * int(folds.get("repeats") or 1):
        return out | {"why": "some folds gave no share"}
    y = outcome(table, plan)
    # stratified folds deal the rows out one by one in the order of their class, the class met
    # first in the table first: what each holds does not turn on the seed
    dealt = y[np.argsort(pd.factorize(np.nan_to_num(y, nan=-1))[0], kind="stable")]
    n = int((~np.isnan(y)).sum())
    share = float(np.mean([np.nanmean(dealt[i::k]) for i in range(k)]))
    out |= {"rows": n, "share": share, "share_said": said["value"]}
    if abs(share - said["value"]) * n > CLOSE:  # in rows of the class
        out |= {"state": "mismatch", "why": "another share of rows holds the class counted"}
    return out


def check(table: pd.DataFrame, plan: dict[str, Any], result: dict[str, Any]) -> dict[str, Any]:
    """``table``: the rows the result was scored on. ``result``: as frozen in ``results/``."""
    item = next(iter(result.get("items") or []), None)
    if item is None:
        return {"state": "unproven", "why": "the run gave no number to compare"}
    if item["evidence"]["method"] != "registered_interval":
        return shares(table, plan, result)
    said, how = item["evidence"], item.get("method") or ""
    weight = (drawing(plan) or {}).get("weight")
    if weight and WEIGHTED not in how and not how.startswith(WRITTEN):
        return {"state": "mismatch",
                "why": f"the plan weighs each row by {weight}, and the result counts them alike"}
    mine = compute(table, plan, item.get("method") or "")
    middle = said["estimate"] if said.get("centre") is None else said["centre"]
    if "rows" not in mine:
        return {**mine, "state": "unproven"}
    # an estimator written for the study is told no units: the rows it read are what it counts
    by_rows = mine["units"] is None or how.startswith(WRITTEN)
    counts = mine["rows"] if by_rows else mine["units"]
    if counts != said["n"]:
        return {**mine, "state": "mismatch",
                "why": f"{counts:,} {'rows' if by_rows else 'units'} by this count, "
                f"{said['n']:,} in the result"}  # fmt: skip
    if "why" in mine:
        return {**mine, "state": "unproven"}
    near = CLOSE * (mine["se"] or said["se"])
    pairs = [("estimate", said["estimate"])]
    if mine["se"] is not None:
        pairs += [("middle", middle), ("se", said["se"])]
    off = [k for k, was in pairs if not abs(mine[k] - was) <= near]
    if off:
        return {**mine, "state": "mismatch",
                "why": f"the estimate is {mine['estimate']:.4g} (standard error "
                f"{mine['se'] or float('nan'):.3g}) by this file, {said['estimate']:.4g} "
                f"({said['se']:.3g}) in the result"}  # fmt: skip
    return {**mine, "state": "match", "interval": mine["se"] is not None}


def main(argv: list[str]) -> int:
    here = Path(__file__).resolve().parent
    splits = json.loads((here / "splits.json").read_text("utf-8"))
    enclosed = (here / splits["table"]).resolve() if splits.get("table") else None
    if enclosed and (not argv or argv[0] in splits["runs"]):
        argv = [str(enclosed), *argv]
    if not argv:
        print(__doc__)
        return 2
    path = Path(argv[0]).resolve()
    table = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)
    bits = np.frombuffer(base64.b64decode(splits["sealed"]), dtype=np.uint8)
    sealed = np.unpackbits(bits)[: splits["rows"]].astype(bool)
    wrong = 0
    for name in argv[1:] or sorted(splits["runs"]):
        run = splits["runs"][name]
        plan = json.loads((here / "protocols" / f"{run['design']}.json").read_text("utf-8"))
        result = json.loads((here / "results" / f"{name}.json").read_text("utf-8"))
        rows = table[sealed if run["part"] == "sealed" else ~sealed].reset_index(drop=True)
        rows = rows.astype((splits.get("blank") or {}) if path == enclosed else {})
        found = check(rows, plan, result)
        wrong += found["state"] == "mismatch"
        print(f"{name}: {found['state']}" + (f" ({found['why']})" if found.get("why") else ""))
    return 1 if wrong else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
