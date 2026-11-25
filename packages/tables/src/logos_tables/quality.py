"""Quality dimensions, structured missingness, text variants and small-cell disclosure control."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

from logos_tables.harmonise import normalise_text
from logos_tables.units import unit_candidates

_SIZE_KEYS = ("count", "n")
#: Units that say a count is not a number of rows (the permutations of a null); a count with no
#: such unit stays checked. Kept in step with ``logos_engine.disclosure.NON_ROW_UNITS``.
NON_ROW_UNITS = frozenset({"permutations"})
_WHOLES = ("rows_checked", "n_rows")  # the rows the other counts of one check are counted among
_SIDES = ("below", "above")  # the two sides of a range: together they are ``failing``
_CHANCE_SHUFFLES = 20  # column shuffles that give the count of repeated rows by chance
_CHANCE_SPREADS = 3.0  # standard deviations of that count that a real excess must pass
_CHANCE_SEED = 20240501  # fixed, so that a table gives the same count wherever it is read
DEFAULT_MIN_FILLED_SHARE = 0.5  # filled share of a row that can count as a copy of another


def _pending(reason: str) -> dict[str, Any]:
    return {"value": None, "reason": reason}


def _repeat_count(codes: np.ndarray) -> int:
    return int(pd.DataFrame(codes).duplicated().sum())


def repeated_rows_above_chance(
    frame: pd.DataFrame,
    identifiers: Sequence[str] = (),
    min_filled_share: float = DEFAULT_MIN_FILLED_SHARE,
) -> int:
    """Rows that repeat an earlier row, beyond what chance explains.

    Identifier columns, and every column whose value differs on every row, take no part: a copy
    entered under a fresh row number is still a copy. A table with few possible answer patterns
    (a survey of short items) repeats rows by chance, so the count is compared with the count
    after each column is shuffled on its own, which keeps every column's levels and breaks the
    rows. The gap counts only above ``_CHANCE_SPREADS`` standard deviations of that baseline;
    otherwise it is 0. A strong association between columns repeats rows a little more than the
    baseline; the gap then shows a few rows, never the repeats of every respondent.

    Only rows with at least ``min_filled_share`` of the compared columns filled count: people who
    stopped after two answers match each other without any record being entered twice."""
    codes = _pattern_codes(frame, identifiers)
    return 0 if codes is None else _repeats_above_chance(_mostly_filled(codes, min_filled_share))


def _mostly_filled(codes: np.ndarray, min_filled_share: float) -> np.ndarray:
    """The rows of ``codes`` with at least ``min_filled_share`` of the columns filled (a missing
    cell has the code -1)."""
    return codes[(codes >= 0).mean(axis=1) >= min_filled_share]


def _pattern_codes(frame: pd.DataFrame, identifiers: Sequence[str]) -> np.ndarray | None:
    """The answer pattern of every row as integer codes, one column per compared column; None when
    no column is compared."""
    skip = set(identifiers)
    names = [
        c
        for c in frame.columns
        if c not in skip and not (len(frame) > 1 and frame[c].nunique(dropna=False) == len(frame))
    ]
    if not names or len(frame) < 2:
        return None
    return np.column_stack([pd.factorize(frame[c])[0] for c in names])


def _repeats_above_chance(codes: np.ndarray) -> int:
    if len(codes) < 2:
        return 0
    observed = _repeat_count(codes)
    if observed == 0:
        return 0
    rng = np.random.default_rng(_CHANCE_SEED)
    chance = [
        _repeat_count(
            np.column_stack([rng.permutation(codes[:, j]) for j in range(codes.shape[1])])
        )
        for _ in range(_CHANCE_SHUFFLES)
    ]
    excess = observed - float(np.mean(chance))
    return int(round(excess)) if excess > _CHANCE_SPREADS * float(np.std(chance)) else 0


def copy_classes(
    frame: pd.DataFrame,
    identifiers: Sequence[str] = (),
    min_filled_share: float = DEFAULT_MIN_FILLED_SHARE,
) -> np.ndarray | None:
    """The class of every row among the rows identical in every compared column (as in
    ``repeated_rows_above_chance``), numbered in order of first appearance; None when the table
    repeats no rows above chance. A table whose rows repeat only by chance (a survey of short
    items) has no copies to keep together."""
    codes = _pattern_codes(frame, identifiers)
    if codes is None or _repeats_above_chance(_mostly_filled(codes, min_filled_share)) == 0:
        return None
    return pd.DataFrame(codes).groupby(list(range(codes.shape[1])), sort=False).ngroup().to_numpy()


def profile_quality(
    frame: pd.DataFrame,
    min_cell: int,
    identifiers: Sequence[str] = (),
    min_filled_share: float = DEFAULT_MIN_FILLED_SHARE,
) -> dict[str, Any]:
    """The five quality dimensions per column; validity and consistency wait for data checks.
    ``duplicate_rows`` is the count of rows repeated above chance, among the rows with at least
    ``min_filled_share`` of their columns filled."""
    rows = len(frame)
    columns: dict[str, Any] = {}
    for name in frame.columns:
        present = frame[name].dropna()
        if len(present) < min_cell:
            uniqueness: Any = _pending(f"fewer than {min_cell} non-missing rows")
        else:
            uniqueness = {"value": round(float(present.nunique() / len(present)), 4)}
        columns[str(name)] = {
            "completeness": {"value": round(len(present) / rows, 4) if rows else None},
            "validity": _pending("no check yet"),
            "consistency": _pending("no check yet"),
            "uniqueness": uniqueness,
        }
    dates = [c for c in frame.columns if pd.api.types.is_datetime64_any_dtype(frame[c])]
    timeliness: dict[str, Any] = _pending("not measured from the rows")
    if dates:
        years = pd.concat([frame[c].dropna().dt.year for c in dates])
        if len(years):
            timeliness = {"min_year": int(years.min()), "max_year": int(years.max())}
    return {
        "rows": rows,
        "duplicate_rows": repeated_rows_above_chance(frame, identifiers, min_filled_share),
        "unit_candidates": unit_candidates(frame, identifiers),
        "timeliness": timeliness,
        "columns": columns,
    }


def _is_count(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def suppress_counts(counts: Mapping[str, Any], min_cell: int) -> dict[str, Any]:
    """Replace every count between 1 and ``min_cell - 1`` by None; zero, None and a value that is
    no count (a flag, a text, a share) stay. Every small count a table answer, a finding or a
    published artifact withholds is withheld by this rule."""
    return {k: None if _is_count(v) and 0 < v < min_cell else v for k, v in counts.items()}


def names_small(part: int, whole: int, min_cell: int) -> bool:
    """Whether showing ``part`` of ``whole`` names a count between 1 and ``min_cell - 1``: the part
    itself, or what is left of the whole."""
    return 0 < part < min_cell or 0 < whole - part < min_cell


def suppress_together(counts: Mapping[str, Any], min_cell: int) -> dict[str, Any]:
    """``suppress_counts`` of the counts of one check, which add up, so that no small count comes
    back by subtraction: a part goes when what is left of the rows it is counted among is small,
    and ``below`` and ``above`` go together when either of them or ``failing`` went."""
    shown = suppress_counts(counts, min_cell)
    whole = next((counts[k] for k in _WHOLES if _is_count(counts.get(k))), None)
    for key, part in counts.items():
        if whole is not None and key not in _WHOLES and _is_count(part):
            shown[key] = None if names_small(part, whole, min_cell) else shown[key]
    sides = [side for side in _SIDES if side in shown]
    if len(sides) == len(_SIDES) and None in (shown.get("failing"), *(shown[s] for s in sides)):
        shown.update(dict.fromkeys(sides))
    return shown


def disclosure_violations(obj: Any, min_cell: int) -> list[str]:
    """Paths of every integer under a key ``count`` or ``n`` between 1 and ``min_cell - 1``,
    outside an object that declares a non-row unit (``NON_ROW_UNITS``). Kept in step with
    ``logos_engine.disclosure.small_cells``."""
    paths: list[str] = []

    def walk(node: Any, path: str) -> None:
        if isinstance(node, dict):
            if node.get("unit") in NON_ROW_UNITS:
                return
            y = node.get("y")
            figure_not_rows = isinstance(y, dict) and y.get("unit") in NON_ROW_UNITS
            for key, value in node.items():
                if figure_not_rows and key == "rows":
                    continue
                here = f"{path}.{key}" if path else str(key)
                if (
                    key in _SIZE_KEYS
                    and isinstance(value, int)
                    and not isinstance(value, bool)
                    and 0 < value < min_cell
                ):
                    paths.append(here)
                else:
                    walk(value, here)
        elif isinstance(node, list | tuple):
            for i, value in enumerate(node):
                walk(value, f"{path}[{i}]")

    walk(obj, "")
    return paths


def text_variants(frame: pd.DataFrame) -> list[dict]:
    """Text columns whose cells change under ``normalise_text``: curly quotes, odd spaces."""
    found = []
    for column in frame.columns:
        series = frame[column]
        if not (pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series)):
            continue
        texts = series.dropna()
        texts = texts[texts.map(lambda v: isinstance(v, str))]
        changed = {v for v in texts.unique() if normalise_text(v) != v}
        if changed:
            found.append(
                {
                    "id": f"text:{column}",
                    "kind": "text_variants",
                    "columns": [str(column)],
                    "counts": {"n_changed": int(texts.isin(changed).sum())},
                    "source": "code",
                }
            )
    return found
