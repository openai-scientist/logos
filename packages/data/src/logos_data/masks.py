"""Which cells of a column are valid answers, after the file's missing codes and the card's
decisions. Pure pandas over one column: no stage, no model."""

from __future__ import annotations

import warnings
from collections import Counter
from collections.abc import Collection, Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from pandas._libs.parsers import STR_NA_VALUES
from pandas.tseries.api import guess_datetime_format

from logos_data.harmonise import numbers_of

#: Words a file writes for a missing value, compared without case and edge spaces: the one
#: fallback list, read only for a column whose source declares no missing codes of its own.
MISSING_WORDS = (
    "unknown",
    "?",
    "n/a",
    "na",
    "none",
    "missing",
    "null",
    "nan",
    "-",
    ".",
    "not known",
    "not available",
    "#n/a",
)
#: The spellings of those words that pandas itself reads as missing (``read_csv``'s default
#: ``na_values``): only these are made missing without review; the others are reported.
MISSING_TOKENS = tuple(sorted(t for t in STR_NA_VALUES if t.strip().lower() in MISSING_WORDS))
#: ``DataFrame.attrs`` key of the tokens ``as_missing`` made missing, and the anomaly they raise.
TOKEN_ATTR = "missing_tokens"
#: ``DataFrame.attrs`` key of the tokens that may be answers in a column, not its empty cells.
TOKEN_DOUBT_ATTR = "missing_token_doubts"
#: A token that names an answer as easily as it names none: a sleep disorder called "None".
_ANSWER_WORDS = frozenset({"None"})
#: Share of a column's filled cells that parse as numbers for a number column; the profile reads
#: the same share.
NUMERIC_SHARE = 0.95


def _is_text(cells: pd.Series) -> bool:
    return cells.dtype == object or pd.api.types.is_string_dtype(cells)


def _trimmed(cells: pd.Series) -> pd.Series:
    """The cells of a text column without their edge whitespace, as the profile reads them."""
    return cells.astype("string").str.strip()


class _SharedCounts(dict[str, Any]):
    """Counts nobody changes after they are made. pandas deep-copies the attributes of a frame at
    every operation, so each frame made from the table shares this one instead."""

    def __deepcopy__(self, memo: dict[int, Any]) -> _SharedCounts:
        return self


def _may_be_answer(word: str, cells: pd.Series, rest: pd.Series) -> bool:
    """Whether a token may be an answer in this column: it names an answer as easily as none, or
    the column also holds empty cells, so the token is not how this file writes an empty cell, or
    ``NA`` stands among two-letter codes, where it reads as a code (North America)."""
    if word in _ANSWER_WORDS or cells.isna().any() or cells.eq("").any():
        return True
    codes = rest.str.fullmatch("[A-Z]{2}").fillna(False).astype(bool)
    return word == "NA" and bool(codes.mean() >= NUMERIC_SHARE)


def _token_counts(
    frame: pd.DataFrame, keep: Mapping[str, Collection[str]]
) -> tuple[dict[str, Any], dict[str, list[str]]]:
    """Per text column, the rows that hold each token of ``MISSING_TOKENS`` that is not kept, and
    the tokens that may be answers there. A column is numeric, and left out, when
    ``NUMERIC_SHARE`` of its other cells parse."""
    found: dict[str, Any] = {}
    doubts: dict[str, list[str]] = {}
    for column in frame.columns:
        if not _is_text(frame[column]):
            continue
        cells = _trimmed(frame[column])
        counts = cells[cells.isin(MISSING_TOKENS)].value_counts()
        counts = counts[[w for w in counts.index if w not in set(keep.get(column, ()))]]
        if counts.empty:
            continue
        rest = cells[~cells.isin(["", *MISSING_TOKENS])].dropna()
        if rest.empty or numbers_of(rest).notna().mean() >= NUMERIC_SHARE:
            continue
        found[str(column)] = {str(w): int(n) for w, n in counts.items()}
        doubts[str(column)] = [str(w) for w in counts.index if _may_be_answer(str(w), cells, rest)]
    return found, doubts


def as_missing(
    frame: pd.DataFrame, keep: Mapping[str, Collection[str]] | None = None
) -> pd.DataFrame:
    """``frame`` with every empty cell and every token of ``MISSING_TOKENS`` missing, read without
    the edge whitespace as the profile reads them, except the words ``keep`` names per column:
    they are answers (a student's ``keep_word_as_level``). The text-column tokens that went missing
    are counted in ``out.attrs[TOKEN_ATTR]``, which the ``token_words`` operation reports. Compared
    with ``pandas.read_csv``: its ``na_values`` and ``keep_default_na`` also name the words of one
    column, but at read time, before any review."""
    keep = keep or {}
    empty = ["", *MISSING_TOKENS]
    cells = frame.isin(empty)
    for column in frame.columns:
        if _is_text(frame[column]):
            cells[column] = _trimmed(frame[column]).isin(empty).fillna(False).astype(bool)
    for column, words in keep.items():
        if column in frame.columns:
            kept = _trimmed(frame[column]).isin(list(words)).fillna(False).astype(bool)
            cells[column] &= ~kept
    out = frame.mask(cells)
    found, doubts = _token_counts(frame, keep)
    out.attrs = {
        **frame.attrs,
        TOKEN_ATTR: _SharedCounts(found),
        TOKEN_DOUBT_ATTR: _SharedCounts(doubts),
    }
    return out


def number_text(value: float) -> str:
    """A stored number as text: ``7.0`` is ``7``."""
    return str(int(value)) if float(value).is_integer() else repr(float(value))


@dataclass
class Cells:
    """The cells of one column after the missing cells are set aside."""

    vtype: str  # numeric | string | date
    n_valid: int
    numbers: pd.Series | None = None  # valid numeric part, float
    text: pd.Series | None = None  # valid strings (the non-numeric part for text codes)
    user_codes: dict[str, int] = field(default_factory=dict)  # user-missing code -> rows
    missing_source: str | None = None
    text_codes: bool = False


def _finite(numbers: pd.Series) -> pd.Series:
    return numbers.where(np.isfinite(numbers))


def date_format(cells: pd.Series, sample: int = 200) -> str | None:
    """The date format pandas infers most often over the first ``sample`` filled cells, when it
    names a day; None when no cell reads as a date. A year alone (``2020``) is no date."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # pandas warns of the day-first reading
        guesses = Counter(guess_datetime_format(str(c)) for c in cells.dropna().head(sample))
    formats = [(n, f) for f, n in guesses.items() if f is not None and "%d" in f]
    return max(formats)[1] if formats else None


def _is_date(valid: pd.Series, share: float) -> bool:
    found = date_format(valid)
    if found is None:
        return False
    parsed = pd.to_datetime(valid, format=found, errors="coerce")
    return bool(parsed.notna().mean() >= share)


def _coded(column: pd.Series, text: pd.Series, codes: list[str]) -> pd.Series:
    """True where the cell holds one of the codes: as a number in a numeric column (SPSS and Stata
    give float columns: the code "99" is the cell 99.0), as text otherwise."""
    numbers = [n for n in (_number(c) for c in codes) if n is not None]
    if pd.api.types.is_numeric_dtype(column) and not pd.api.types.is_bool_dtype(column):
        return column.isin(numbers)
    coded = text.isin(codes).fillna(False)
    if numbers:
        # a text column spells one number several ways: the code "-99" is also the cell "-99.0"
        parsed = pd.to_numeric(text, errors="coerce")
        coded = coded | parsed.isin(numbers).fillna(False)
    return coded


def _number(code: str) -> float | None:
    try:
        return float(code)
    except ValueError:
        return None


def coded_cells(column: pd.Series, codes: list[str]) -> pd.Series:
    """True for each cell of the column that holds one of the codes, however the file spells it."""
    return _coded(column, column.astype("string").str.strip(), codes).astype(bool)


def occurs(column: pd.Series, code: str) -> bool:
    """True when some cell of the column holds the code, however the file spells the number."""
    return bool(coded_cells(column, [code]).any())
