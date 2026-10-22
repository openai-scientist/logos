"""Labels from a codebook table: one row per variable, the variable name in one column."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import pandas as pd

if TYPE_CHECKING:
    from logos_dataset.reading import Loaded

MIN_SHARE = 0.3  # of the data's column names a codebook column must contain
LABEL_COLUMNS = ("label", "question", "description", "text", "prompt", "variable_label")
SUB_COLUMNS = ("sub", "item", "subquestion", "option")
UNMATCHED_LISTED = 50


@dataclass
class CodebookMatch:
    member: str
    labels: dict[str, str]  # data column -> label
    unmatched: list[str]  # data columns the codebook does not name


def _text(column: pd.Series) -> pd.Series:
    return column.fillna("").astype(str).str.strip()


def _find(table: pd.DataFrame, names: tuple[str, ...], skip: set[str]) -> str | None:
    lowered = {str(c).strip().lower(): str(c) for c in table.columns if str(c) not in skip}
    return next((lowered[n] for n in names if n in lowered), None)


def _longest_text(table: pd.DataFrame, skip: set[str]) -> str | None:
    best, best_len = None, 0.0
    for column in table.columns:
        if str(column) in skip:
            continue
        length = _text(table[column]).str.len().mean()
        if length > best_len:
            best, best_len = str(column), length
    return best


def _key_column(table: pd.DataFrame, names: set[str]) -> tuple[str | None, float]:
    best, share = None, 0.0
    for column in table.columns:
        found = len(set(_text(table[column])) & names) / len(names)
        if found > share:
            best, share = str(column), found
    return best, share


def names_a_column(table: pd.DataFrame, columns: list[str]) -> bool:
    """True when some column of ``table`` holds the name of at least one of ``columns``."""
    names = {c.strip() for c in columns if c.strip()}
    return bool(names) and _key_column(table, names)[1] > 0


def find_codebook(tables: dict[str, pd.DataFrame], columns: list[str]) -> CodebookMatch | None:
    """The candidate table with a column that names at least 30 % of ``columns``, else None."""
    from logos_dataset.profiling import MISSING_TOKENS  # profiling imports reading imports this

    names = {c.strip() for c in columns if c.strip()}
    if not names:
        return None
    best: tuple[float, str, str] | None = None
    for member, table in tables.items():
        key, share = _key_column(table, names)
        if key is not None and share >= MIN_SHARE and (best is None or share > best[0]):
            best = (share, member, key)
    if best is None:
        return None
    _, member, key = best
    table = tables[member]
    sub = _find(table, SUB_COLUMNS, {key})
    skip = {key, *([sub] if sub else [])}
    label = _find(table, LABEL_COLUMNS, skip) or _longest_text(table, skip)
    if label is None:
        return None
    keys = _text(table[key])
    labels_text = _text(table[label])
    sub_text = _text(table[sub]) if sub else None
    by_name: dict[str, str] = {}
    for row, name in enumerate(keys):
        text = labels_text.iloc[row]
        if not name or not text or name in by_name:
            continue
        extra = sub_text.iloc[row] if sub_text is not None else ""
        if extra in MISSING_TOKENS:  # a missing token is an empty cell, not a sub-question
            extra = ""
        by_name[name] = f"{text} — {extra}" if extra else text
    labels = {c: by_name[c.strip()] for c in columns if c.strip() in by_name}
    return CodebookMatch(member, labels, [c for c in columns if c not in labels])


def apply_codebook(loaded: Loaded, match: CodebookMatch) -> None:
    """Add codebook labels to ``loaded``; a label read from the data file wins."""
    for name, text in match.labels.items():
        if name not in loaded.labels:
            loaded.labels[name] = text
            loaded.label_sources[name] = "codebook"
    loaded.codebook_match = {
        "member": match.member,
        "matched": len(match.labels),
        "unmatched": match.unmatched[:UNMATCHED_LISTED],
        "unmatched_total": len(match.unmatched),
    }
