"""The table of a research line made of several files: the primary table, the files stacked under
it (the same columns, more rows) and the lookup tables joined to it (more columns, by a key).

A research line declares its files once, when it opens, and the core studies the one table they
make: the checks, the seal, the steps and the publication all read it, so nothing downstream
needs to know it came from several files. Stacking comes first, then the lookups, so a lookup
reaches every stacked row. The combination is code: the same files give the same table, and its
hash names it.

Nothing is combined that would change what the data mean without a person seeing it first.
``measure`` says what a combination would do (rows each file adds, rows a lookup finds no match
for, the columns it brings) and the refusals name the rule:

- ``stack_columns_differ``: a stacked file has other columns than the primary table;
- ``stack_types_differ``: a column holds numbers in one file and text in another;
- ``source_column_taken``: the column that names each row's file already exists;
- ``lookup_key_missing``: the key is not a column of both tables;
- ``lookup_key_not_unique``: a key value names several rows of the lookup (the join would copy
  rows of the primary table);
- ``column_clash``: a lookup brings a column the table already has.

Only names and counts are reported: never a value of a row."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pandas as pd
from pandas.api import types as ptypes

#: The column naming the file each row came from, added when files are stacked.
SOURCE_COLUMN = "source_file"
#: How a file takes part in a research line.
ROLES = ("primary", "stack", "lookup")


class CombineRefused(ValueError):
    """The files cannot make one table as declared; ``reason`` names the rule."""

    def __init__(self, reason: str, message: str, **details: Any) -> None:
        super().__init__(message)
        self.reason = reason
        self.details = details


@dataclass
class Part:
    """A file besides the primary table: its role (``stack`` or ``lookup``), the label rows
    from it carry, its table and, for a lookup, the key column it shares with the table."""

    role: str
    label: str
    frame: pd.DataFrame
    key: str | None = None
    report: dict[str, Any] = field(default_factory=dict)


def _family(series: pd.Series) -> str:
    if ptypes.is_bool_dtype(series):
        return "bool"
    if ptypes.is_numeric_dtype(series):
        return "number"
    if ptypes.is_datetime64_any_dtype(series):
        return "time"
    return "text"


def _stack(table: pd.DataFrame, label: str, parts: list[Part]) -> pd.DataFrame:
    stacks = [p for p in parts if p.role == "stack"]
    if not stacks:
        return table
    if SOURCE_COLUMN in table.columns:
        raise CombineRefused(
            "source_column_taken",
            f"the table already has a column {SOURCE_COLUMN}: rename it before stacking files",
        )
    columns = [str(c) for c in table.columns]
    frames = [table.assign(**{SOURCE_COLUMN: label})]
    for part in stacks:
        theirs = [str(c) for c in part.frame.columns]
        missing = [c for c in columns if c not in theirs]
        extra = [c for c in theirs if c not in columns]
        if missing or extra:
            raise CombineRefused(
                "stack_columns_differ",
                f"{part.label} has other columns than the primary table "
                f"(missing: {', '.join(missing) or 'none'}; extra: {', '.join(extra) or 'none'})",
                missing=missing,
                extra=extra,
            )
        clashing = [
            c
            for c in columns
            if part.frame[c].notna().any()
            and table[c].notna().any()
            and _family(part.frame[c]) != _family(table[c])
        ]
        if clashing:
            raise CombineRefused(
                "stack_types_differ",
                f"{part.label} holds other kinds of values than the primary table in: "
                + ", ".join(clashing),
                columns=clashing,
            )
        part.report = {"role": "stack", "label": part.label, "rows": len(part.frame)}
        frames.append(part.frame[columns].assign(**{SOURCE_COLUMN: part.label}))
    return pd.concat(frames, ignore_index=True)


def _keys(series: pd.Series, numeric: bool) -> pd.Series:
    """A key column as the join compares it: numbers by value (``1`` and ``1.0`` are one key),
    anything else as trimmed text; a missing cell matches nothing."""
    if numeric:
        return pd.to_numeric(series, errors="coerce").astype("Float64")
    if isinstance(series.dtype, pd.StringDtype):
        return series.str.strip()
    return series.map(lambda v: None if pd.isna(v) else str(v).strip()).astype("string")


def _numeric_key(*columns: pd.Series) -> bool:
    for column in columns:
        present = column.dropna()
        if present.empty:
            continue
        if ptypes.is_numeric_dtype(present) and not ptypes.is_bool_dtype(present):
            continue
        if pd.to_numeric(present.iloc[:1], errors="coerce").isna().any():
            return False
        if len(present) > 1 and pd.to_numeric(present, errors="coerce").isna().any():
            return False
    return True


def _lookup(table: pd.DataFrame, part: Part) -> pd.DataFrame:
    key = part.key
    if not key or key not in table.columns or key not in part.frame.columns:
        raise CombineRefused(
            "lookup_key_missing",
            f"the key {key!r} must be a column of the table and of {part.label}",
            key=key,
        )
    brought = [str(c) for c in part.frame.columns if c != key]
    clash = [c for c in brought if c in table.columns]
    if clash:
        raise CombineRefused(
            "column_clash",
            f"{part.label} brings columns the table already has: {', '.join(clash)}",
            columns=clash,
        )
    numeric = _numeric_key(table[key], part.frame[key])
    theirs = _keys(part.frame[key], numeric)
    repeated = int(theirs.dropna().duplicated().sum())
    if repeated:
        raise CombineRefused(
            "lookup_key_not_unique",
            f"{repeated} key values of {part.label} name more than one row: joining would copy "
            "rows of the table",
            repeated=repeated,
        )
    ours = _keys(table[key], numeric)
    right = part.frame.drop(columns=[key]).assign(_join_key=theirs.to_numpy())
    right = right[right["_join_key"].notna()]
    joined = table.assign(_join_key=ours.to_numpy()).merge(
        right, on="_join_key", how="left", validate="many_to_one", sort=False
    )
    valid_keys = set(right["_join_key"].dropna().tolist())
    matched = sum(1 for value in ours.dropna().tolist() if value in valid_keys)
    part.report = {
        "role": "lookup",
        "label": part.label,
        "key": key,
        "rows": len(part.frame),
        "matched_rows": matched,
        "unmatched_rows": int(len(table) - matched),
        "columns_added": brought,
    }
    return joined.drop(columns=["_join_key"]).reset_index(drop=True)


def combine(primary: pd.DataFrame, label: str, parts: list[Part]) -> tuple[pd.DataFrame, dict]:
    """The research line's table: ``primary`` (its rows labelled ``label`` when files are
    stacked), the stacked files under it, then each lookup joined by its key; and what each
    file did. Refused (``CombineRefused``) when the files cannot make one table as declared."""
    table = _stack(primary.reset_index(drop=True), label, parts)
    for part in parts:
        if part.role == "lookup":
            table = _lookup(table, part)
    report = {
        "primary": {"label": label, "rows": len(primary)},
        "parts": [p.report for p in parts if p.role in ("stack", "lookup")],
        "rows": len(table),
        "columns": [str(c) for c in table.columns],
    }
    return table.reset_index(drop=True), report
