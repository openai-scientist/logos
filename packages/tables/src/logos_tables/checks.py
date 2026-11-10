"""Executable data checks. A check reports counts of failing rows, never the rows."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import Any, Literal

import pandas as pd
from pydantic import BaseModel, Field

CheckKind = Literal["range", "levels", "not_greater", "unique", "not_missing"]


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


def failing_mask(frame: pd.DataFrame, check: DataCheck) -> pd.Series:
    """True for the rows that fail ``check``; rows the check cannot judge are False."""
    cols = check.columns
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
        allowed = {_level_text(v) for v in check.params.get("allowed", [])}
        return series.notna() & ~series.map(_level_text).isin(allowed)
    if check.kind == "not_greater":
        return _numeric(frame[cols[0]]) > _numeric(frame[cols[1]])
    if check.kind == "unique":
        sub = frame[cols]
        return sub.notna().all(axis=1) & sub.duplicated(keep="first")
    return frame[cols[0]].isna()


def _level_text(value: object) -> str:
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
                numbers[c] = pd.to_numeric(frame[c], errors="coerce")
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
