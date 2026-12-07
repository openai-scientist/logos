"""Which cells of a column are valid answers, after the file's missing codes and the card's
decisions. Pure pandas over one column: no stage, no model."""

from __future__ import annotations

import warnings
from collections import Counter
from collections.abc import Collection, Mapping
from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np
import pandas as pd
from pandas._libs.parsers import STR_NA_VALUES
from pandas.tseries.api import guess_datetime_format
from scipy.stats import binomtest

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
TOKEN_ANOMALY = "token_as_missing"
#: ``DataFrame.attrs`` key of the tokens that may be answers in a column, not its empty cells.
TOKEN_DOUBT_ATTR = "missing_token_doubts"
#: A token that names an answer as easily as it names none: a sleep disorder called "None".
_ANSWER_WORDS = frozenset({"None"})
#: Share of a column's filled cells that parse as numbers for a number column; the profile reads
#: the same share.
NUMERIC_SHARE = 0.95
_TOKEN_FORMATS = frozenset({"csv", "tsv", "xlsx", "parquet"})
_PARSE_SAMPLE = 1000
#: Confidence of the bound on a sample's share of numbers that lets a column skip the full parse.
_SAMPLE_CONFIDENCE = 0.999


class _Source(Protocol):
    format: str


class HasMissingCodes(Protocol):
    """What the masks read of a table: where it came from and the missing codes its file named."""

    source: _Source
    user_missing: dict[str, list[str]]


class ParseSettings(Protocol):
    """The two knobs that decide whether a text column is numeric."""

    numeric_share: float
    text_codes_max: int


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


def _native_cells(series: pd.Series, codes: list[str]) -> Cells:
    numbers = _finite(series.astype(float))
    wanted: dict[str, float] = {}
    for code in codes:
        try:
            wanted[code] = float(code)
        except ValueError:
            continue
    counts = {code: int((numbers == value).sum()) for code, value in wanted.items()}
    user = numbers.isin(list(wanted.values())) if wanted else pd.Series(False, index=numbers.index)
    valid = numbers[~user].dropna()
    return Cells(
        "numeric",
        len(valid),
        numbers=valid,
        user_codes={c: n for c, n in counts.items() if n},
        missing_source="file" if codes else None,
    )


def _text_cells(
    series: pd.Series, name: str, loaded: HasMissingCodes, settings: ParseSettings
) -> Cells:
    stripped = series.astype("str").fillna("").str.strip()
    empty = stripped == ""
    if loaded.source.format in _TOKEN_FORMATS:
        user = stripped.isin(MISSING_TOKENS)
        present = set(stripped[user].unique())
        codes = [t for t in MISSING_TOKENS if t in present]
        source = "code" if codes else None
    else:
        codes = loaded.user_missing.get(name, [])
        user = stripped.isin(codes) if codes else pd.Series(False, index=stripped.index)
        source = "file" if codes else None
    counts = stripped[user].value_counts()
    user_codes = {c: int(counts[c]) for c in codes if c in counts.index}
    valid = stripped[~empty & ~user]
    if valid.empty:
        return Cells("string", 0, text=valid, user_codes=user_codes, missing_source=source)
    if _plainly_text(valid, settings.numeric_share):
        numbers = pd.Series(np.nan, index=valid.index)
    else:
        read = pd.to_numeric(valid, errors="coerce")
        numbers = _finite(read)
        # an infinite cell counts as a native column counts it: a missing value, not a word
        infinite = read.notna() & numbers.isna()
        valid, numbers = valid[~infinite], numbers[~infinite]
        if valid.empty:
            return Cells(
                "numeric", 0, numbers=numbers, user_codes=user_codes, missing_source=source
            )
    parsed = numbers.notna()
    share = float(parsed.mean())
    if parsed.all():
        return Cells(
            "numeric", len(valid), numbers=numbers, user_codes=user_codes, missing_source=source
        )
    rest = valid[~parsed]
    if share >= settings.numeric_share and rest.nunique() <= settings.text_codes_max:
        return Cells(
            "string",
            len(valid),
            numbers=numbers.dropna(),
            text=rest,
            user_codes=user_codes,
            missing_source=source,
            text_codes=True,
        )
    if _is_date(valid, settings.numeric_share):
        return Cells("date", len(valid), user_codes=user_codes, missing_source=source)
    return Cells("string", len(valid), text=valid, user_codes=user_codes, missing_source=source)


def _plainly_text(valid: pd.Series, numeric_share: float) -> bool:
    """True when an even sample of the cells is so far from numeric that the whole column cannot
    reach ``numeric_share``: the upper bound of the sample's share of numbers (Clopper-Pearson, at
    ``_SAMPLE_CONFIDENCE``) is below it. It saves parsing every cell of a free-text column."""
    if len(valid) <= _PARSE_SAMPLE:
        return False
    sample = valid.iloc[:: len(valid) // _PARSE_SAMPLE]
    parsed = int(pd.to_numeric(sample, errors="coerce").notna().sum())
    bound = binomtest(parsed, len(sample)).proportion_ci(_SAMPLE_CONFIDENCE).high
    return bool(bound < numeric_share)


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


def column_cells(
    series: pd.Series, name: str, loaded: HasMissingCodes, settings: ParseSettings
) -> Cells:
    if pd.api.types.is_datetime64_any_dtype(series):
        return Cells("date", int(series.notna().sum()))
    if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
        return _native_cells(series, loaded.user_missing.get(name, []))
    return _text_cells(series, name, loaded, settings)


def valid_mask(
    series: pd.Series, name: str, loaded: HasMissingCodes, settings: ParseSettings
) -> pd.Series:
    """True for the rows whose cell is a valid answer: not empty and not a user-missing code."""
    cells = column_cells(series, name, loaded, settings)
    valid = pd.Series(False, index=series.index)
    if cells.vtype == "date":
        stripped = series.astype("str").str.strip()
        return series.notna() & ~stripped.isin(["", *MISSING_TOKENS])
    for part in (cells.numbers, cells.text):
        if part is not None:
            valid.loc[part.index] = True
    return valid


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


def settled_mask(column: pd.Series, v: Any, valid: pd.Series) -> pd.Series:
    """``valid`` after the card's decisions: a blank that means 0 is an answer, and a level the
    researcher made missing is not. A blank settled as 0 counts as an answer wherever the column
    is counted, not as missing."""
    text = column.astype("string").str.strip()
    # A file writes an empty cell as "" or as a token such as "NA".
    blank = column.isna() | text.eq("").fillna(False) | text.isin(MISSING_TOKENS).fillna(False)
    if v.blank_means is not None:
        valid = valid | blank
    if v.missing_values:
        coded = _coded(column, text, v.missing_values)
        valid = valid & ~(coded & ~blank if v.blank_means is not None else coded)
    return valid
