"""Executable data checks. A check reports counts of failing rows, never the rows."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import Any, Literal

import pandas as pd
from pydantic import BaseModel, Field

from logos_tables.harmonise import numbers_of

CheckKind = Literal[
    "range",
    "levels",
    "not_greater",
    "unique",
    "not_missing",
    "date_order",
    "sum_equals",
    "not_asked",
    "conditional_levels",
    "conditional_max",
]
#: The kinds that state a rule between columns. ``columns`` of each:
#: ``date_order`` the earlier date, then the later; ``sum_equals`` the total, then its parts;
#: ``not_asked`` the column that gates, then the column that must be empty at the gate's
#: ``levels``; ``conditional_levels`` the gate (``when``), then the column that may hold only
#: ``allowed``; ``conditional_max`` the number, then the band column whose ``limits`` are
#: ``[level, highest value]`` pairs.
CROSS_KINDS = ("date_order", "sum_equals", "not_asked", "conditional_levels", "conditional_max")


class DataCheck(BaseModel):
    id: str
    kind: CheckKind
    columns: list[str]
    params: dict[str, Any] = Field(default_factory=dict)
    source_mark: str = ""


class CheckRun(BaseModel):
    check_id: str
    rows_checked: int
    failing: int
    below: int | None = None
    above: int | None = None
    status: Literal["pass", "fail"]


def _numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def _dates(series: pd.Series) -> pd.Series:
    return pd.to_datetime(series, errors="coerce", format="mixed")


def _levels_in(series: pd.Series, levels: Iterable[object]) -> pd.Series:
    wanted = {level_text(v) for v in levels}
    return series.notna() & series.map(level_text).isin(wanted)


def _judged_cross(frame: pd.DataFrame, check: DataCheck) -> pd.Series:
    """The rows a rule between columns can judge."""
    cols, params = check.columns, check.params
    if check.kind == "date_order":
        return _dates(frame[cols[0]]).notna() & _dates(frame[cols[1]]).notna()
    if check.kind == "sum_equals":
        return _numeric(frame[cols[0]]).notna() & pd.concat(
            [_numeric(frame[c]).notna() for c in cols[1:]], axis=1
        ).all(axis=1)
    if check.kind == "not_asked":
        return _levels_in(frame[cols[0]], params.get("levels", []))
    if check.kind == "conditional_levels":
        return _levels_in(frame[cols[0]], params.get("when", [])) & frame[cols[1]].notna()
    limited = _levels_in(frame[cols[1]], [level for level, _ in params.get("limits", [])])
    return limited & _numeric(frame[cols[0]]).notna()


def _failing_cross(frame: pd.DataFrame, check: DataCheck, judged: pd.Series) -> pd.Series:
    cols, params = check.columns, check.params
    if check.kind == "date_order":
        return judged & (_dates(frame[cols[0]]) > _dates(frame[cols[1]]))
    if check.kind == "sum_equals":
        parts = sum(_numeric(frame[c]) for c in cols[1:])
        total = _numeric(frame[cols[0]])
        return judged & ((total - parts).abs() > float(params.get("tolerance", 0)) * total.abs())
    if check.kind == "not_asked":
        return judged & frame[cols[1]].notna()
    if check.kind == "conditional_levels":
        return judged & ~_levels_in(frame[cols[1]], params.get("allowed", []))
    limit = frame[cols[1]].map(level_text).map({level_text(k): v for k, v in params["limits"]})
    return judged & (_numeric(frame[cols[0]]) > limit)


def failing_mask(frame: pd.DataFrame, check: DataCheck) -> pd.Series:
    """True for the rows that fail ``check``; rows the check cannot judge are False."""
    cols = check.columns
    if check.kind in CROSS_KINDS:
        return _failing_cross(frame, check, _judged_cross(frame, check))
    if check.kind == "range":
        values = _numeric(frame[cols[0]])
        lo, hi = check.params.get("min"), check.params.get("max")
        bad = pd.Series(False, index=frame.index)
        if lo is not None:
            bad |= values < lo
        if hi is not None:
            bad |= values > hi
        return bad
    if check.kind == "levels":
        series = frame[cols[0]]
        allowed = {level_text(v) for v in check.params.get("allowed", [])}
        delimiter = check.params.get("delimiter")
        if not delimiter:
            return series.notna() & ~series.map(level_text).isin(allowed)

        # a column of several answers per row: a cell fails when one of its answers is not allowed
        def outside(cell: object) -> bool:
            answers = [t for t in str(cell).split(delimiter) if t.strip()]
            return any(level_text(t) not in allowed for t in answers)

        return series.notna() & series.map(outside).astype(bool)
    if check.kind == "not_greater":
        return _numeric(frame[cols[0]]) > _numeric(frame[cols[1]])
    if check.kind == "unique":
        sub = frame[cols]
        return sub.notna().all(axis=1) & sub.duplicated(keep="first")
    return frame[cols[0]].isna()


def level_text(value: object) -> str:
    """A level as text, with a whole number in its short form: a file read as floats holds 1.0
    where the dictionary lists 1, and the two are one level."""
    text = str(value).strip()
    try:
        number = float(text)
    except ValueError:
        return text
    return str(int(number)) if number.is_integer() else text


def run_check(frame: pd.DataFrame, check: DataCheck) -> CheckRun:
    """Count the rows that fail ``check``. ``unique`` counts each repeat after the first."""
    cols = check.columns
    below = above = None
    if check.kind in CROSS_KINDS:
        judged = _judged_cross(frame, check)
        failing = int(_failing_cross(frame, check, judged).sum())
        return CheckRun(
            check_id=check.id,
            rows_checked=int(judged.sum()),
            failing=failing,
            status="fail" if failing else "pass",
        )
    if check.kind == "range":
        values = _numeric(frame[cols[0]])
        checked = int(values.notna().sum())
        lo, hi = check.params.get("min"), check.params.get("max")
        below = int((values < lo).sum()) if lo is not None else 0
        above = int((values > hi).sum()) if hi is not None else 0
    elif check.kind == "levels":
        checked = int(frame[cols[0]].notna().sum())
    elif check.kind == "not_greater":
        checked = int((_numeric(frame[cols[0]]).notna() & _numeric(frame[cols[1]]).notna()).sum())
    elif check.kind == "unique":
        checked = int(frame[cols].notna().all(axis=1).sum())
    else:
        checked = len(frame)
    failing = int(failing_mask(frame, check).sum())
    return CheckRun(
        check_id=check.id,
        rows_checked=checked,
        failing=failing,
        below=below,
        above=above,
        status="fail" if failing else "pass",
    )


def compile_dictionary(dictionary_rows: Iterable[Mapping[str, Any]]) -> list[DataCheck]:
    """One check per dictionary attribute that states a rule.

    A row names its ``column`` and may carry ``min`` and ``max`` (valid range), ``levels``
    (allowed values), ``unique`` (the column is a key) and a ``source_mark``.
    """
    checks: list[DataCheck] = []
    for row in dictionary_rows:
        column = row.get("column")
        if not column:
            continue
        mark = str(row.get("source_mark") or "")
        if row.get("min") is not None or row.get("max") is not None:
            params = {k: row[k] for k in ("min", "max") if row.get(k) is not None}
            checks.append(
                DataCheck(
                    id=f"range:{column}",
                    kind="range",
                    columns=[column],
                    params=params,
                    source_mark=mark,
                )
            )
        if row.get("levels"):
            checks.append(
                DataCheck(
                    id=f"levels:{column}",
                    kind="levels",
                    columns=[column],
                    params={"allowed": list(row["levels"])},
                    source_mark=mark,
                )
            )
        if row.get("unique"):
            checks.append(
                DataCheck(id=f"unique:{column}", kind="unique", columns=[column], source_mark=mark)
            )
    return checks


def order_candidates(
    frame: pd.DataFrame,
    groups: Mapping[str, Sequence[str]],
    min_cell: int,
    max_share: float,
    min_levels: int,
) -> list[dict[str, Any]]:
    """Pairs of numeric columns of one group (columns that share a unit) that are almost always in
    one order. Over the rows where both are present (at least ``min_cell``), the rarer order is
    present but at most ``max_share`` of them. ``lo`` is the column that is usually the smaller;
    ``violations`` counts the rows where it exceeds ``hi``. A column with ``min_levels`` or fewer
    distinct values (a rating scale, a small count) is left out. Counts only."""
    numbers: dict[str, pd.Series] = {}
    found: list[dict[str, Any]] = []
    for columns in groups.values():
        for c in columns:
            if c not in numbers:
                numbers[c] = numbers_of(frame[c])
        wide = [c for c in columns if numbers[c].nunique() > min_levels]
        for i, a in enumerate(wide):
            for b in wide[i + 1 :]:
                both = numbers[a].notna() & numbers[b].notna()
                n = int(both.sum())
                if n < min_cell:
                    continue
                above = int((numbers[a][both] > numbers[b][both]).sum())
                below = int((numbers[a][both] < numbers[b][both]).sum())
                rarer = min(above, below)
                if rarer == 0 or rarer / n > max_share:
                    continue
                lo, hi = (a, b) if above < below else (b, a)
                found.append({"lo": lo, "hi": hi, "rows": n, "violations": rarer})
    return found
