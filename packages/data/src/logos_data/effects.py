"""What a piece of code did to a table, measured one top-level statement at a time.

The code is run statement by statement on the table the Workspace may read. After each statement
every DataFrame in scope is compared with what it held before and with the frame it was taken from.
An effect is reported only when a count changed; nothing here guesses intent, and nothing here holds
a sentence for a reader: only keys, numbers and values.

Effects:

- ``rows_dropped``: a frame holds fewer rows than the frame it was taken from. The dropped rows are
  kept (a sample) so the researcher can open them.
- ``cells_blanked``: a column holds missing cells where the column it copies had a value.

Beside the effects the result carries ``grain`` (what one row of the result stands for), ``support``
(the rows behind each group, counted here and compared with the ``n`` the code wrote) and ``limits``
(what could not be measured).

The module imports only the standard library, numpy and pandas: its source is copied into the
sandbox that runs the code, where it is called as a script (see ``main``).
"""

from __future__ import annotations

import ast
import json
import sys
import threading
from typing import Any

import numpy as np
import pandas as pd

#: Kept per effect so the researcher can open the rows; the counts are always exact.
SAMPLE_ROWS = 50
#: A frame with more rows than this is not copied between statements, so it is not measured.
MAX_TRACED_ROWS = 200_000
#: Modules the code may import and still be traced; any other is reported as a limit.
TRACED_MODULES = frozenset({"numpy", "pandas"})

_PATCH = threading.Lock()


def _frames(ns: dict[str, Any]) -> dict[str, pd.DataFrame]:
    return {k: v for k, v in ns.items() if isinstance(v, pd.DataFrame) and not k.startswith("_")}


def _numbers(s: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(s):
        return s.astype("float64")
    return pd.to_numeric(s, errors="coerce")


def _source_of(col: pd.Series, frame: pd.DataFrame, candidates: list[str]) -> str | None:
    """The column ``col`` copies wherever ``col`` has a value: the one it was derived from."""
    kept = col.notna()
    if not kept.any():
        return None
    for name in candidates:
        src = frame[name]
        if not src.index.equals(col.index):
            continue
        a, b = col[kept], src[kept]
        same = bool((a.astype(str) == b.astype(str)).all())
        if not same and pd.api.types.is_numeric_dtype(b):
            same = bool(np.allclose(_numbers(a), _numbers(b), equal_nan=True))
        if same:
            return name
    return None


def _top(values: pd.Series, k: int = 3) -> list[dict[str, Any]]:
    counts = values.astype(str).value_counts().head(k)
    return [{"value": v, "count": int(c)} for v, c in counts.items()]


def _records(frame: pd.DataFrame) -> list[dict[str, Any]]:
    return json.loads(frame.head(SAMPLE_ROWS).to_json(orient="records", date_format="iso"))


def _imports(tree: ast.AST) -> set[str]:
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            found.add(node.module.split(".")[0])
    return found


def _untraced(tree: ast.AST) -> list[str]:
    allowed = TRACED_MODULES | set(sys.stdlib_module_names)
    return sorted(m for m in _imports(tree) if m not in allowed and m != "__future__")


def _statement_imports(stmt: ast.stmt) -> bool:
    return isinstance(stmt, (ast.Import, ast.ImportFrom))


def trace(code: str, table: pd.DataFrame, output_variable: str) -> dict[str, Any]:
    """Run ``code`` statement by statement on ``table`` and return the measured effects."""
    return _run(code, table, output_variable)[0]


def _run(
    code: str, table: pd.DataFrame, output_variable: str
) -> tuple[dict[str, Any], pd.DataFrame | None]:
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return {
            "status": "error",
            "error": f"SyntaxError: {exc}",
            "effects": [],
            "limits": [],
        }, None
    effects: list[dict[str, Any]] = []
    limits: list[str] = [f"untraced_import:{m}" for m in _untraced(tree)]
    named = {
        n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str)
    }
    ns: dict[str, Any] = {"__name__": "__trace__"}
    before: dict[str, pd.DataFrame] = {}
    lines = code.splitlines()

    def failed(exc: Exception) -> tuple[dict[str, Any], None]:
        error = f"{type(exc).__name__}: {exc}"[:300]
        return {"status": "error", "error": error, "effects": effects, "limits": limits}, None

    with _PATCH:
        real_parquet, real_csv = pd.read_parquet, pd.read_csv
        pd.read_parquet = lambda *a, **k: table.copy()  # type: ignore[assignment]
        pd.read_csv = lambda *a, **k: table.copy()  # type: ignore[assignment]
        try:
            for stmt in tree.body:
                text = "\n".join(lines[stmt.lineno - 1 : stmt.end_lineno]).strip()
                try:
                    exec(compile(ast.Module([stmt], []), "<code>", "exec"), ns)  # noqa: S102
                except ImportError as exc:
                    if not _statement_imports(stmt):
                        return failed(exc)
                    continue  # the module is reported in limits; the rest of the code still runs
                except Exception as exc:  # noqa: BLE001 - the code's own error, reported as such
                    return failed(exc)
                now = _frames(ns)
                for name, frame in now.items():
                    if len(frame) > MAX_TRACED_ROWS:
                        _limit(limits, f"frame_too_large:{name}")
                        continue
                    old = before.get(name)
                    parent_name, parent = _parent(name, frame, old, before)
                    _row_effect(effects, stmt, text, name, frame, parent_name, parent, named)
                    reference = old if old is not None else parent
                    _blank_effect(effects, stmt, text, name, frame, reference)
                before = {k: v.copy() for k, v in now.items() if len(v) <= MAX_TRACED_ROWS}
        finally:
            pd.read_parquet, pd.read_csv = real_parquet, real_csv
    result = ns.get(output_variable)
    if not isinstance(result, pd.DataFrame):
        error = f"no DataFrame named {output_variable}"
        return {"status": "error", "error": error, "effects": effects, "limits": limits}, None
    out: dict[str, Any] = {
        "status": "ok",
        "effects": effects,
        "grain": _grain(result, table),
        "support": _support(
            result, {k: v for k, v in before.items() if k != output_variable}, table, named
        ),
        "limits": limits,
    }
    return out, result


def _limit(limits: list[str], item: str) -> None:
    if item not in limits:
        limits.append(item)


def _parent(
    name: str,
    frame: pd.DataFrame,
    old: pd.DataFrame | None,
    before: dict[str, pd.DataFrame],
) -> tuple[str | None, pd.DataFrame | None]:
    """The frame this one was taken from: itself before the statement, or another frame whose
    columns and row labels hold this one's."""
    if old is not None and _taken_from(frame, old):
        return name, old
    best: tuple[str | None, pd.DataFrame | None] = (None, None)
    for other, cand in before.items():
        if other == name or len(cand) <= 0:
            continue
        shared = set(frame.columns) & set(cand.columns)
        enough = len(shared) >= max(1, len(frame.columns) // 2)
        smaller = best[1] is None or len(cand) < len(best[1])
        if enough and smaller and _taken_from(frame, cand):
            best = (other, cand)
    return best


def _taken_from(frame: pd.DataFrame, cand: pd.DataFrame) -> bool:
    """``frame``'s rows are rows of ``cand``: the same labels and the same values in the shared
    columns (an aggregate numbered 0..k shares labels with its source, never its values)."""
    shared = [c for c in frame.columns if c in cand.columns]
    if not shared or not frame.index.isin(cand.index).all() or frame.index.has_duplicates:
        return False
    if cand.index.has_duplicates:
        return False
    a = frame[shared].astype(str)
    b = cand.loc[frame.index, shared].astype(str)
    return bool((a.to_numpy() == b.to_numpy()).all())


def _row_effect(
    effects: list[dict[str, Any]],
    stmt: ast.stmt,
    text: str,
    name: str,
    frame: pd.DataFrame,
    parent_name: str | None,
    parent: pd.DataFrame | None,
    named: set[str],
) -> None:
    if parent is None or len(frame) >= len(parent):
        return
    dropped = parent.loc[~parent.index.isin(frame.index)]
    if dropped.empty:
        return
    # the columns the code names whose dropped rows hold values no kept row holds
    kept = parent.loc[parent.index.isin(frame.index)]
    marks = []
    for col in [c for c in parent.columns if c in named]:
        gone = dropped[col].astype(str).value_counts()
        if not len(gone) or len(gone) > 3:
            continue
        if not kept[col].astype(str).isin(gone.index).any():
            values = [{"value": v, "count": int(c)} for v, c in gone.items()]
            marks.append({"column": str(col), "values": values})
    effects.append(
        {
            "kind": "rows_dropped",
            "line": stmt.lineno,
            "code": text[:240],
            "frame": name,
            "source_frame": parent_name,
            "before": len(parent),
            "after": len(frame),
            "dropped": len(dropped),
            "marks": marks,
            "sample": _records(dropped),
        }
    )


def _blank_effect(
    effects: list[dict[str, Any]],
    stmt: ast.stmt,
    text: str,
    name: str,
    frame: pd.DataFrame,
    reference: pd.DataFrame | None,
) -> None:
    if reference is None or reference.index.has_duplicates or frame.index.has_duplicates:
        return
    common = frame.index.intersection(reference.index)
    if not len(common):
        return
    for col in frame.columns:
        now_missing = frame.loc[common, col].isna()
        if not now_missing.any():
            continue
        if col in reference.columns:
            source = col
        else:
            candidates = [c for c in reference.columns if c != col]
            source = _source_of(frame.loc[common, col], reference.loc[common], candidates)
        if source is None:
            continue
        src = reference.loc[common, source]
        blanked = now_missing & src.notna()
        if not blanked.any():
            continue
        effects.append(
            {
                "kind": "cells_blanked",
                "line": stmt.lineno,
                "code": text[:240],
                "frame": name,
                "column": str(col),
                "source": str(source),
                "count": int(blanked.sum()),
                "of": int(src.notna().sum()),
                "values": _top(src[blanked]),
            }
        )


def _grain(result: pd.DataFrame, table: pd.DataFrame) -> dict[str, Any]:
    """What one row of the result stands for: the result's columns that name rows of the table and
    together tell its rows apart."""
    keys = [c for c in result.columns if c in table.columns and not result[c].duplicated().any()]
    if not keys:
        keys = [c for c in result.columns if c in table.columns]
    return {
        "rows": len(result),
        "keys": [str(k) for k in keys[:1]],
        "distinct_in_table": {str(k): int(table[k].nunique()) for k in keys[:1]},
    }


def _support(
    result: pd.DataFrame,
    frames: dict[str, pd.DataFrame],
    table: pd.DataFrame,
    named: set[str],
) -> dict[str, Any] | None:
    """The rows behind each group of the result, counted on the last frame that holds the group
    column, and the missing cells there in each numeric column the code made or names."""
    keys = [c for c in result.columns if c in table.columns]
    if not keys:
        return None
    key = keys[0]
    grouped_name: str | None = None
    grouped: pd.DataFrame | None = None
    for name, frame in frames.items():  # insertion order: the last frame with the key wins
        if key in frame.columns and len(frame) > len(result):
            grouped_name, grouped = name, frame
    if grouped is None:
        return None
    counts = grouped.groupby(key, dropna=False).size()
    missing = {
        str(c): int(grouped[c].isna().sum())
        for c in grouped.columns
        if pd.api.types.is_numeric_dtype(grouped[c])
        and grouped[c].isna().any()
        and (c not in table.columns or c in named)
        and c != key
    }
    declared = next((c for c in result.columns if str(c).lower() == "n"), None)
    agrees: bool | None = None
    if declared is not None:
        measured = counts.rename("measured").reset_index().astype({key: str})
        joined = result[[key, declared]].astype({key: str}).merge(measured, on=key, how="left")
        agrees = bool(
            (pd.to_numeric(joined[declared], errors="coerce") == joined["measured"]).all()
        )
    by_group = {
        str(c): {
            str(k): int(v)
            for k, v in grouped[c]
            .isna()
            .groupby(grouped[key], dropna=False)
            .sum()
            .head(400)
            .items()
        }
        for c in missing
    }
    return {
        "key": str(key),
        "frame": grouped_name,
        "rows": len(grouped),
        "groups": int(counts.size),
        "declared_n": str(declared) if declared is not None else None,
        "agrees": agrees,
        "measured": {str(k): int(v) for k, v in counts.head(400).items()},
        "missing": missing,
        "missing_by_group": by_group,
    }


def main(argv: list[str]) -> int:
    """``python effects.py table.parquet code.py <output_variable> result.parquet effects.json``:
    one command in the sandbox gives the result and what the code did to the data."""
    table_path, code_path, output_variable, result_path, effects_path = argv
    table = pd.read_parquet(table_path)
    with open(code_path, encoding="utf-8") as handle:
        code = handle.read()
    effects, result = _run(code, table, output_variable)
    if result is not None:
        result.to_parquet(result_path)
    with open(effects_path, "w", encoding="utf-8") as handle:
        json.dump(effects, handle, ensure_ascii=False, default=str)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
