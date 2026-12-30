"""The measured effect of a change of layer 2, before anyone approves it: the rows dropped or
added, the rows and cells changed (and changed to missing), the columns added or removed, whether
the outcome was touched, a numeric summary of each affected column before and after, which
findings of the suite went away or appeared, and, for a column whose cells become missing, how
the rows that held the code fall across the column most tied to which rows hold it (``code_rows``):
a code said to mean "does not apply" shows there the rows where it applies after all. Only counts
and summaries leave, never a row; two changed cells (``examples``) go on the owner's card alone.

The suite is run without its outcome checks (no seal is given), so a preview reads no outcome
and writes no look."""

from __future__ import annotations

import re
from collections import Counter, OrderedDict
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from logos_data.checks import level_text
from logos_data.objects import DatasetVersion, Finding
from logos_data.params import Params
from logos_data.record import MemoryRecord
from logos_dataset import suite
from logos_dataset.findings import CLEAR, SKIPPED
from logos_dataset.layers import Ingested, Readable, frame_sha256
from logos_dataset.profile import profile
from logos_dataset.seal import SealGate
from logos_dataset.steps import Outcomes, flag_columns, protected_of, same_cells

TOP_LEVELS = 5


def findings_of(
    frame: pd.DataFrame,
    version: DatasetVersion,
    readable: Readable,
    outcome: Outcomes,
    p: Params,
) -> list[Finding]:
    """The suite's findings over ``frame`` (a layer 2 of ``version``, or a part of it), without
    the checks that read the outcome; every column of ``outcome`` is set aside. The rows are
    renumbered: no check reads their identity. The flags ``to_missing`` wrote are left out: each
    repeats the finding its step answered."""
    frame = frame.reset_index(drop=True)
    frame = frame.drop(columns=sorted(flag_columns(frame.columns)))
    key = (version.id, frame_sha256(frame), repr(outcome), repr(p))
    if key not in _FOUND:
        _FOUND[key] = _suite(frame, version, readable, outcome, p)
        while len(_FOUND) > FOUND_KEPT:
            _FOUND.popitem(last=False)
    _FOUND.move_to_end(key)
    return list(_FOUND[key])


#: the suite's findings on a table, by what they depend on: the data version (its reader), the
#: table's content, the columns set aside and the parameters. A preview, a comparison or a
#: verification of a table already checked reads them here instead of running the suite again.
_FOUND: OrderedDict[tuple[str, ...], list[Finding]] = OrderedDict()
FOUND_KEPT = 16


def _suite(
    frame: pd.DataFrame, version: DatasetVersion, readable: Readable, outcome: Outcomes, p: Params
) -> list[Finding]:
    table = Readable(
        frame,
        readable.reader,
        readable.options,
        value_labels=readable.value_labels,
        declared_missing={k: v for k, v in readable.declared_missing.items() if k in frame},
    )
    ingested = Ingested(version, table)
    prof = profile(ingested, [o for o in protected_of(outcome) if o in frame.columns], p)
    return suite.run(prof, version, SealGate(frame, None, MemoryRecord()), p=p)


def signature(finding: Finding) -> tuple[str, str, tuple[str, ...]]:
    return (finding.check, finding.kind, tuple(finding.columns))


def problems(findings: list[Finding]) -> list[Finding]:
    """The findings that say something was found: neither clear nor skipped."""
    return [f for f in findings if f.kind not in (CLEAR, SKIPPED)]


def finding_change(before: list[Finding], after: list[Finding]) -> dict[str, list[dict]]:
    def described(found: list[Finding], keys: set) -> list[dict]:
        seen, out = set(), []
        for f in found:
            key = signature(f)
            if key in keys and key not in seen:
                seen.add(key)
                out.append({"check": f.check, "kind": f.kind, "columns": list(f.columns)})
        return out

    old = {signature(f) for f in problems(before)}
    new = {signature(f) for f in problems(after)}
    return {
        "gone": described(problems(before), old - new),
        "new": described(problems(after), new - old),
    }


def summary(series: pd.Series, min_cell: int, top: int | None = TOP_LEVELS) -> dict[str, Any]:
    """A column in numbers: its size, missing cells and, for numbers, mean, spread and quantiles;
    for text, the count of distinct values and of the most common levels. A level held by fewer
    than ``min_cell`` rows is left out, name and count: a rare text may be one row's value.
    ``top``: the most levels given (None: all of them)."""
    out: dict[str, Any] = {"n": int(len(series)), "missing": int(series.isna().sum())}
    numeric = pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series)
    if numeric:
        values = series.dropna().astype(float)
        if len(values):
            q = values.quantile([0.0, 0.25, 0.5, 0.75, 1.0]).round(6).tolist()
            out.update(
                mean=round(float(values.mean()), 6),
                sd=round(float(values.std()), 6) if len(values) > 1 else 0.0,
                quantiles_0_25_50_75_100=q,
            )
        return out
    counts = series.dropna().astype(str).value_counts()
    out["distinct"] = int(len(counts))
    common = counts[counts >= min_cell].head(top if top is not None else len(counts))
    out["top"] = {str(k): int(v) for k, v in common.items()}
    return out


def _respaced(old: pd.Series, new: pd.Series) -> np.ndarray:
    """True where both cells are text and one is the other with edge spaces removed or added."""
    if pd.api.types.is_numeric_dtype(old) or pd.api.types.is_numeric_dtype(new):
        return np.zeros(len(old), dtype=bool)
    pairs = zip(old.tolist(), new.tolist(), strict=True)
    return np.array(
        [isinstance(a, str) and isinstance(b, str) and a != b and a.strip() == b.strip()
         for a, b in pairs],
        dtype=bool,
    )  # fmt: skip


def _cell(value: Any) -> str:
    if pd.isna(value):
        return "(empty)"
    if isinstance(value, pd.Timestamp):
        return value.strftime("%Y-%m-%d" if value == value.normalize() else "%Y-%m-%d %H:%M")
    if isinstance(value, float):
        return f"{value:.10g}"
    return str(value)


def examples(
    before: pd.DataFrame, after: pd.DataFrame, outcome: Outcomes, most: int = 2
) -> list[dict[str, str]]:
    """The commonest cells a step changes, each as it is and as it will be, no two written alike:
    what the owner of the table checks a change by. Cells of their own table, so they go on the
    card and never to the model; none of a column of ``outcome``."""
    common = before.index.intersection(after.index)
    out: list[dict[str, str]] = []
    shapes: set[tuple[str, str]] = set()
    for name in [
        c for c in before.columns if c in after.columns and c not in protected_of(outcome)
    ]:
        old, new = before.loc[common, name], after.loc[common, name]
        differ = ~same_cells(old, new) | _respaced(old, new)
        if not differ.any():
            continue
        pairs = Counter(zip(old[differ].map(_cell), new[differ].map(_cell), strict=True))
        # a date that tells its day from its month shows more than one that does not
        for (was, now), _ in sorted(
            pairs.items(), key=lambda x: (-x[1], -max(map(int, re.findall(r"\b\d\d\b", x[0][0])),
                                                     default=0))
        ):  # fmt: skip
            shape = (str(name), re.sub(r"\d", "9", was) if re.search(r"\d", was) else was)
            if was != now and shape not in shapes:
                shapes.add(shape)
                out.append({"column": str(name), "before": was, "after": now})
            if len(out) == most:
                return out
    return out


def frame_change(before: pd.DataFrame, after: pd.DataFrame, outcome: Outcomes) -> dict[str, Any]:
    """Rows and cells that differ between two versions of one table, matched by row identity;
    ``outcome_touched``: a step changed a cell of a column of ``outcome``."""
    common = before.index.intersection(after.index)
    shared = [c for c in before.columns if c in after.columns]
    changed = np.zeros(len(common), dtype=bool)
    cells = to_missing = 0
    by_column: dict[str, int] = {}
    for name in shared:
        old, new = before.loc[common, name], after.loc[common, name]
        # edge spaces are no new meaning, yet "WEST " and "WEST" are two levels to an analysis
        differ = ~same_cells(old, new) | _respaced(old, new)
        n = int(differ.sum())
        if n:
            by_column[str(name)] = n
        cells += n
        to_missing += int((differ & new.isna().to_numpy() & old.notna().to_numpy()).sum())
        changed |= differ
    return {
        "rows_before": int(len(before)),
        "rows_after": int(len(after)),
        "rows_dropped": int(len(before.index.difference(after.index))),
        "rows_added": int(len(after.index.difference(before.index))),
        "rows_changed": int(changed.sum()),
        "cells_changed": cells,
        "cells_to_missing": to_missing,
        "cells_by_column": by_column,
        "columns_added": [str(c) for c in after.columns if c not in before.columns],
        "columns_removed": [str(c) for c in before.columns if c not in after.columns],
        "outcome_touched": any(by_column.get(o, 0) > 0 for o in protected_of(outcome)),
    }


def _cramers_v(mask: pd.Series, levels: pd.Series) -> float | None:
    """Cramér's V between holding the code and the levels of another column."""
    table = pd.crosstab(mask, levels)
    if min(table.shape) < 2:
        return None
    chi2 = stats.chi2_contingency(table, correction=False)[0]
    return float(np.sqrt(chi2 / (int(table.to_numpy().sum()) * (min(table.shape) - 1))))


def code_rows(
    before: pd.DataFrame, after: pd.DataFrame, outcome: Outcomes, p: Params
) -> dict[str, dict[str, Any]]:
    """For each column some cells of which become missing: among the other columns of at most
    ``max_gate_levels`` levels (no outcome, no flag), the one whose levels are most tied to which
    rows held the code (Cramér's V), and the rows with and without the code at each of its levels.
    A level fewer than ``min_cell`` rows hold is counted under ``other levels``, unnamed."""
    protected = set(protected_of(outcome))
    flags = flag_columns(before.columns)
    out: dict[str, dict[str, Any]] = {}
    texts: dict[Any, pd.Series] = {}

    def levels_of(other: Any) -> pd.Series:
        """The column's levels as text, each distinct value read once."""
        if other not in texts:
            series = before[other]
            mapping = {value: level_text(value) for value in series.dropna().unique()}
            texts[other] = series.map(mapping).astype("object")
        return texts[other]

    for column in before.columns:
        if column in protected or column not in after.columns:
            continue
        coded = before[column].notna() & after[column].isna()
        if not coded.any() or coded.all():
            continue
        best: tuple[float, str, pd.Series] | None = None
        for other in before.columns:
            if other in (column, *protected) or other in flags:
                continue
            levels = levels_of(other)
            if not 2 <= levels.nunique() <= p.max_gate_levels:
                continue
            tie = _cramers_v(coded, levels.fillna("(missing)"))
            if tie is not None and (best is None or tie > best[0]):
                best = (tie, str(other), levels.fillna("(missing)"))
        if best is None:
            continue
        tie, other, levels = best
        table = pd.crosstab(levels, coded)
        named, rare = {}, {"code": 0, "other": 0}
        for level, row in table.iterrows():
            counts = {"code": int(row.get(True, 0)), "other": int(row.get(False, 0))}
            if sum(counts.values()) >= p.min_cell:
                named[str(level)] = counts
            else:
                rare = {k: rare[k] + v for k, v in counts.items()}
        out[str(column)] = {
            "column": other,
            "cramers_v": round(tie, 3),
            "levels": named,
            **({"other_levels": rare} if any(rare.values()) else {}),
        }
    return out


def impact(
    before: pd.DataFrame,
    after: pd.DataFrame,
    *,
    version: DatasetVersion,
    readable: Readable,
    outcome: Outcomes,
    columns: list[str],
    p: Params,
) -> dict[str, Any]:
    """Everything the preview shows, for the columns ``columns`` and those the change added; no
    column of ``outcome`` is summarised."""
    change = frame_change(before, after, outcome)
    protected = protected_of(outcome)
    shown = [c for c in [*columns, *change["columns_added"]] if c not in protected]
    distributions = {
        str(c): {
            "before": summary(before[c], p.min_cell) if c in before else None,
            "after": summary(after[c], p.min_cell) if c in after else None,
        }
        for c in dict.fromkeys(shown)
    }
    findings = finding_change(
        findings_of(before, version, readable, outcome, p),
        findings_of(after, version, readable, outcome, p),
    )
    return {
        **change,
        "distributions": distributions,
        "findings": findings,
        "code_rows": code_rows(before, after, outcome, p),
    }
