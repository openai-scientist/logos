"""Which cells of a column are valid answers, after the file's missing codes and the card's
decisions. Pure pandas over one column: no stage, no model."""

from __future__ import annotations

import re
import warnings
from collections import Counter
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from pandas._libs.parsers import STR_NA_VALUES
from pandas.tseries.api import guess_datetime_format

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
def _is_text(cells: pd.Series) -> bool:
    return cells.dtype == object or pd.api.types.is_string_dtype(cells)


def _trimmed(cells: pd.Series) -> pd.Series:
    """The cells of a text column without their edge whitespace, as the profile reads them."""
    return cells.astype("string").str.strip()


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


#: a date with a year of two digits, which pandas infers no format for
_SHORT_YEAR = r"\d{1,2}([-/.])\d{1,2}\1\d{2}"


def _date_shares(cells: pd.Series, sample: int = 200) -> dict[str, float]:
    """Each format that may write these dates, and the share of the filled cells it reads: the
    formats pandas infers over the first ``sample`` distinct cells, each with day and month
    exchanged too (pandas reads 03/04/2024 month first, whatever the other cells say). A year
    alone (``2020``) is no date."""
    counts = _trimmed(cells).replace("", pd.NA).dropna().value_counts(sort=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # pandas warns of the day-first reading
        guesses = Counter(guess_datetime_format(c) for c in counts.index[:sample])
    formats = [f for f, _ in guesses.most_common() if f is not None and "%d" in f]
    if any(f.startswith("%Y-%m-%d") for f in formats) and len(formats) > 1:
        formats.append("ISO8601")  # days beside days with an hour
    if not formats and counts.index[:sample].str.fullmatch(_SHORT_YEAR).any():
        mark = next(c[-3] for c in counts.index[:sample] if re.fullmatch(_SHORT_YEAR, c))
        formats = [mark.join(f) for f in (("%m", "%d", "%y"), ("%y", "%m", "%d"))]
    formats += [
        f.translate({ord("d"): "m", ord("m"): "d"}) for f in formats if re.match("%[dm].%[dm]", f)
    ]
    text = pd.Series(counts.index, dtype="string")
    return {
        f: float(counts.to_numpy()[parse_dates(text, f).notna()].sum() / counts.sum())
        for f in dict.fromkeys(formats)
    }


def parse_dates(cells: pd.Series, form: str | None) -> pd.Series:
    """The cells read as times under one format, empty where it does not read them; ``None``
    reads each cell on its own, month first where a cell leaves it open. A time zone is turned
    into UTC."""
    text = _trimmed(cells) if _is_text(cells) else cells
    zoned = form is None or form == "ISO8601" or "%z" in form
    read = pd.to_datetime(text, errors="coerce", format=form or "mixed", utc=zoned)
    return read.dt.tz_localize(None)


def date_formats(cells: pd.Series, day_first: bool | None = None) -> list[str]:
    """The formats that read every filled cell: none when the column is written in several ways,
    two when nothing in it tells day from month and ``day_first`` (what the column's meaning
    says) does not either."""
    fit = [f for f, share in _date_shares(cells).items() if share == 1]
    said = [f for f in fit if f.startswith("%d") is day_first and re.match("%[dm].%[dm]", f)]
    return said or fit


def date_format(cells: pd.Series, day_first: bool | None = None) -> str | None:
    """The one format that reads the most cells of a column, all of them with one meaning; of two
    that read as many, the one ``day_first`` names, else the month first. None when no cell reads
    as a date."""
    shares = _date_shares(cells)
    if not shares:
        return None
    best = max(shares.values())
    tied = sorted((f for f in shares if shares[f] == best), key=lambda f: f.startswith("%d"))
    return next((f for f in tied if day_first and f.startswith("%d")), tied[0]) if best else None


def dates_of(cells: pd.Series, day_first: bool | None = None) -> pd.Series:
    """A column read as times by its one format (``date_format``)."""
    return parse_dates(cells, date_format(cells, day_first) if _is_text(cells) else None)


def _is_date(valid: pd.Series, share: float) -> bool:
    found = date_format(valid)
    if found is None:
        return False
    parsed = pd.to_datetime(valid, format=found, errors="coerce")
    return bool(parsed.notna().mean() >= share)


def _coded(column: pd.Series, text: pd.Series, codes: list[str]) -> pd.Series:
    """True where the cell holds one of the codes: as a number in a numeric column (SPSS and Stata
    give float columns: the code "99" is the cell 99.0), as text otherwise."""
    numbers = [n for n in (number_of(c) for c in codes) if n is not None]
    if pd.api.types.is_numeric_dtype(column) and not pd.api.types.is_bool_dtype(column):
        return column.isin(numbers)
    coded = text.isin(codes).fillna(False)
    if numbers:
        # a text column spells one number several ways: the code "-99" is also the cell "-99.0"
        parsed = pd.to_numeric(text, errors="coerce")
        coded = coded | parsed.isin(numbers).fillna(False)
    return coded


def number_of(code: str) -> float | None:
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
