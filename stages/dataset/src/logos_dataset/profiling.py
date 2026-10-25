"""Profile every column with code: storage type, kind, measure, values, missing codes, summary.

Everything is vectorised pandas over all rows. Nothing here reads a model; the data card says
which attributes came from the file and which from these rules (``*_source``).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
from logos_contract.artifacts import Summary, ValueLabel, Variable

from logos_dataset.reading import number_text

if TYPE_CHECKING:
    from logos_dataset.reading import Loaded
    from logos_dataset.settings import DatasetSettings

#: Strings that mean "no answer" in a text table. Only those present in a column are listed.
MISSING_TOKENS = ("NA", "N/A", "n/a", "NaN", "nan", "null", "NULL", "None", "#N/A")
_TOKEN_FORMATS = frozenset({"csv", "tsv", "xlsx", "parquet"})
# id, uuid or key as a whole token: "ID", "user_id", "ResponseId"; not "Paid", "valid", "Android".
_ID_NAME = re.compile(r"(?i:(?:^|_)(?:id|uuid|key))$|[a-z](?:Id|ID)$")
_PII_NAME = re.compile(r"(?i)e-?mail|phone|name|address|(?<![a-z])ip(?![a-z])")
_EMAIL = r"^[^@\s]+@[^@\s]+\.[^@\s]+$"
_PHONE = r"^\+?[\d\s().-]{9,}$"
_URL = r"^(?:https?://|www\.)\S+$"
_DATE_START = r"^\d{4}-\d{2}-\d{2}"
_PII_SAMPLE = 200
_PARSE_SAMPLE = 1000
_PII_SHARE = 0.2
_MULTI_SHARE = 0.1
_MULTI_MAX_TOKENS = 500
_NEAR_UNIQUE = 0.95
_FLAG_ORDER = (
    "high_missing",
    "constant",
    "many_levels",
    "near_unique",
    "possible_pii",
    "numeric_with_text_codes",
    "possible_missing_code",
    "date",
)
_NINES = re.compile(r"^-?9+(\.0+)?$")
_FENCE = 3.0


@dataclass
class _Cells:
    """The cells of one column after the missing cells are set aside."""

    vtype: str  # numeric | string | date
    n_valid: int
    numbers: pd.Series | None = None  # valid numeric part, float
    text: pd.Series | None = None  # valid strings (the non-numeric part for text codes)
    user_codes: dict[str, int] = field(default_factory=dict)  # user-missing code -> rows
    missing_source: str | None = None
    text_codes: bool = False


def merged_value(k: int) -> str:
    """The one entry that stands for the levels too rare to list by text."""
    return f"<{k} levels below min_cell>"


def is_merged(value: str) -> bool:
    return value.startswith("<") and value.endswith(" levels below min_cell>")


def _significant(value: float) -> float:
    return float(f"{value:.6g}")


def _finite(numbers: pd.Series) -> pd.Series:
    return numbers.where(np.isfinite(numbers))


def _native_cells(series: pd.Series, codes: list[str]) -> _Cells:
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
    return _Cells(
        "numeric",
        len(valid),
        numbers=valid,
        user_codes={c: n for c, n in counts.items() if n},
        missing_source="file" if codes else None,
    )


def _text_cells(series: pd.Series, name: str, loaded: Loaded, settings: DatasetSettings) -> _Cells:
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
        return _Cells("string", 0, text=valid, user_codes=user_codes, missing_source=source)
    if _plainly_text(valid, settings.numeric_share):
        numbers = pd.Series(np.nan, index=valid.index)
    else:
        numbers = _finite(pd.to_numeric(valid, errors="coerce"))
    parsed = numbers.notna()
    share = float(parsed.mean())
    if share == 1.0:
        return _Cells(
            "numeric", len(valid), numbers=numbers, user_codes=user_codes, missing_source=source
        )
    rest = valid[~parsed]
    if share >= settings.numeric_share and rest.nunique() <= settings.text_codes_max:
        return _Cells(
            "string",
            len(valid),
            numbers=numbers.dropna(),
            text=rest,
            user_codes=user_codes,
            missing_source=source,
            text_codes=True,
        )
    if _is_date(valid, settings.numeric_share):
        return _Cells("date", len(valid), user_codes=user_codes, missing_source=source)
    return _Cells("string", len(valid), text=valid, user_codes=user_codes, missing_source=source)


def _plainly_text(valid: pd.Series, numeric_share: float) -> bool:
    """True when an even sample of the cells is so far from numeric that the whole column cannot
    reach ``numeric_share``; it saves parsing every cell of a free-text column."""
    if len(valid) <= _PARSE_SAMPLE:
        return False
    sample = valid.iloc[:: len(valid) // _PARSE_SAMPLE]
    share = float(pd.to_numeric(sample, errors="coerce").notna().mean())
    return share < numeric_share - 0.08


def _is_date(valid: pd.Series, share: float) -> bool:
    if not valid.head(50).str.match(_DATE_START).mean() >= 0.5:
        return False
    parsed = pd.to_datetime(valid, format="ISO8601", errors="coerce")
    return bool(parsed.notna().mean() >= share)


def _cells(series: pd.Series, name: str, loaded: Loaded, settings: DatasetSettings) -> _Cells:
    if pd.api.types.is_datetime64_any_dtype(series):
        return _Cells("date", int(series.notna().sum()))
    if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
        return _native_cells(series, loaded.user_missing.get(name, []))
    return _text_cells(series, name, loaded, settings)


def valid_mask(
    series: pd.Series, name: str, loaded: Loaded, settings: DatasetSettings
) -> pd.Series:
    """True for the rows whose cell is a valid answer: not empty and not a user-missing code."""
    cells = _cells(series, name, loaded, settings)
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


def occurs(column: pd.Series, code: str) -> bool:
    """True when some cell of the column holds the code, however the file spells the number."""
    return bool(_coded(column, column.astype("string").str.strip(), [code]).any())


def _possible_missing_code(numbers: pd.Series | None) -> bool:
    """A column whose lowest or highest cell is a run of nines (``-99``, ``9999``) far outside
    the other values. An age of 99 among ages 20 to 60 is not flagged; ``-99`` is."""
    if numbers is None or len(numbers) < 4:
        return False
    for extreme in (numbers.min(), numbers.max()):
        if not _NINES.match(number_text(float(extreme))):
            continue
        rest = numbers[numbers != extreme]
        if rest.empty:
            continue
        q1, q3 = np.percentile(rest.to_numpy(), [25, 75])
        spread = _FENCE * (q3 - q1)
        if extreme < q1 - spread or extreme > q3 + spread:
            return True
    return False


def settled_mask(column: pd.Series, v: Any, valid: pd.Series) -> pd.Series:
    """``valid`` after the card's decisions: a blank that means 0 is an answer, and a level the
    researcher made missing is not. Live8: WorkExp's blanks were settled as 0 years, yet the
    brief still counted them as missing."""
    text = column.astype("string").str.strip()
    # A file writes an empty cell as "" or a token such as "NA" (seen in the SO survey, WorkExp).
    blank = column.isna() | text.eq("").fillna(False) | text.isin(MISSING_TOKENS).fillna(False)
    if v.blank_means is not None:
        valid = valid | blank
    if v.missing_values:
        coded = _coded(column, text, v.missing_values)
        valid = valid & ~(coded & ~blank if v.blank_means is not None else coded)
    return valid


def _summary(cells: _Cells, n_rows: int, n_distinct: int | None) -> Summary:
    base: dict[str, Any] = {
        "n_valid": cells.n_valid,
        "n_missing": n_rows - cells.n_valid,
        "n_distinct": n_distinct,
    }
    numbers = cells.numbers
    if numbers is None or numbers.empty:
        return Summary(**base)
    q25, median, q75 = np.percentile(numbers.to_numpy(), [25, 50, 75])
    sd = float(numbers.std(ddof=1)) if len(numbers) > 1 else None
    return Summary(
        **base,
        mean=_significant(float(numbers.mean())),
        sd=None if sd is None else _significant(sd),
        min=_significant(float(numbers.min())),
        p25=_significant(float(q25)),
        median=_significant(float(median)),
        p75=_significant(float(q75)),
        max=_significant(float(numbers.max())),
    )


def summarize(column: pd.Series, v: Variable, loaded: Loaded, settings: DatasetSettings) -> Summary:
    """The variable's summary over the rows its card settles as valid, rounded as ``_summary``
    does; it follows a change of the card's missing values."""
    cells = _cells(column, v.name, loaded, settings)
    settled = settled_mask(column, v, valid_mask(column, v.name, loaded, settings))
    numbers = None if cells.numbers is None else cells.numbers[settled.reindex(cells.numbers.index)]
    text = None if cells.text is None else cells.text[settled.reindex(cells.text.index)]
    distinct = (
        None
        if cells.vtype == "date"
        else int(sum(p.nunique() for p in (numbers, text) if p is not None))
    )
    chosen = _Cells(cells.vtype, int(settled.sum()), numbers=numbers, text=text)
    return _summary(chosen, len(column), distinct)


def _ranked(counts: pd.Series) -> pd.Series:
    """Most frequent first; equal counts in the order of the values."""
    return counts.sort_index().sort_values(ascending=False, kind="stable")


def _multi_separator(text: pd.Series) -> str | None:
    for separator in (";", "|"):
        if text.str.contains(separator, regex=False).mean() >= _MULTI_SHARE:
            return separator
    return None


def _tokens(text: pd.Series, separator: str) -> pd.Series:
    tokens = text.str.split(separator).explode().str.strip()
    return tokens[tokens != ""]


def _is_identifier(name: str, cells: _Cells, n_rows: int, n_distinct: int) -> bool:
    if cells.n_valid != n_rows or n_distinct != n_rows or n_rows == 0:
        return False
    if _ID_NAME.search(name):
        return True
    numbers = cells.numbers
    if cells.vtype != "numeric" or numbers is None:
        return False
    return bool((numbers % 1 == 0).all() and numbers.max() - numbers.min() + 1 == n_rows)


def _pii(name: str, cells: _Cells) -> bool:
    if _PII_NAME.search(name):
        return True
    if cells.vtype != "string" or cells.text_codes or cells.text is None or cells.text.empty:
        return False
    sample = cells.text.head(_PII_SAMPLE)
    for pattern in (_EMAIL, _PHONE, _URL):
        hits = sample.str.match(pattern)
        if pattern == _PHONE:
            hits = hits & (sample.str.count(r"\d") >= 9)
        if hits.mean() >= _PII_SHARE:
            return True
    return False


def _value_labels(
    counts: pd.Series, labels: dict[str, str], settings: DatasetSettings, numeric: bool
) -> list[ValueLabel]:
    """The levels with at least ``min_cell`` rows, by text; the rarer ones as one merged entry."""
    values = []
    for key, count in counts[counts >= settings.min_cell].head(settings.max_levels).items():
        value = number_text(key) if numeric else str(key)
        values.append(ValueLabel(value=value, label=labels.get(value), count=int(count)))
    rare = int((counts < settings.min_cell).sum())
    if rare:
        values.append(ValueLabel(value=merged_value(rare), count=None))
    return values


def _missing_values(
    cells: _Cells, labels: dict[str, str], settings: DatasetSettings
) -> list[ValueLabel]:
    return [
        ValueLabel(
            value=code,
            label=labels.get(code),
            count=count if count >= settings.min_cell else None,
            missing=True,
        )
        for code, count in cells.user_codes.items()
    ]


def _variable(
    position: int, name: str, series: pd.Series, loaded: Loaded, settings: DatasetSettings
) -> Variable:
    n_rows = len(series)
    cells = _cells(series, name, loaded, settings)
    labels = loaded.value_labels.get(name, {})
    flags: list[str] = []
    kind = "single"
    delimiter = None
    values: list[ValueLabel] = []
    values_listed = False

    if cells.vtype == "date":
        n_distinct = None
        flags.append("date")
    elif cells.text_codes:
        n_distinct = int(cells.numbers.nunique() + cells.text.nunique())
        flags.append("numeric_with_text_codes")
    elif cells.vtype == "numeric":
        n_distinct = int(cells.numbers.nunique())
    else:
        n_distinct = int(cells.text.nunique())

    if cells.vtype != "date" and _is_identifier(name, cells, n_rows, n_distinct or 0):
        kind = "identifier"
    elif cells.vtype == "string" and not cells.text_codes and cells.n_valid:
        separator = _multi_separator(cells.text)
        tokens = _tokens(cells.text, separator) if separator else None
        if tokens is not None and tokens.nunique() <= _MULTI_MAX_TOKENS:
            kind, delimiter = "multi_response", separator
            n_distinct = int(tokens.nunique())
            counts = _ranked(tokens.value_counts())
            values = _value_labels(counts, labels, settings, numeric=False)
            values_listed = True
            if n_distinct > settings.max_levels:
                flags.append("many_levels")
        elif n_distinct > max(50, 0.5 * cells.n_valid):
            kind = "free_text"

    near_unique = bool(
        kind == "single"
        and cells.vtype == "string"
        and not cells.text_codes
        and cells.n_valid
        and n_distinct
        and n_distinct / cells.n_valid > _NEAR_UNIQUE
    )
    if near_unique:
        kind = "free_text"  # nearly every answer is its own: the text may be a person's words

    measure, measure_source = _measure(name, cells, kind, n_distinct, loaded, settings)

    if kind == "single" and cells.vtype != "date":
        if cells.text_codes:
            values = _value_labels(_ranked(cells.text.value_counts()), labels, settings, False)
            values_listed = True
        elif cells.vtype == "numeric" and (measure != "scale" or labels):
            counts = cells.numbers.value_counts()
            # an ordinal variable lists its values in the order of the scale, not by frequency
            counts = counts.sort_index() if measure == "ordinal" else _ranked(counts)
            if len(counts) > settings.max_levels:
                flags.append("many_levels")  # too many levels to list: none is shown
            else:
                values = _value_labels(counts, labels, settings, numeric=True)
                values_listed = True
        elif cells.vtype == "string":
            counts = _ranked(cells.text.value_counts())
            if len(counts) > settings.max_levels:
                flags.append("many_levels")
            else:
                values = _value_labels(counts, labels, settings, numeric=False)
                values_listed = True
    if kind in ("single", "multi_response") and cells.user_codes:
        values = [*values, *_missing_values(cells, labels, settings)]
        values_listed = True

    n_missing = n_rows - cells.n_valid
    if n_rows and n_missing / n_rows > settings.high_missing:
        flags.append("high_missing")
    if (n_distinct if n_distinct is not None else 2) <= 1 and cells.vtype != "date":
        flags.append("constant")
    if near_unique or (
        kind == "free_text"
        and cells.vtype == "string"
        and cells.n_valid
        and n_distinct
        and n_distinct / cells.n_valid > _NEAR_UNIQUE
    ):
        flags.append("near_unique")
    if _pii(name, cells):
        flags.append("possible_pii")
    if cells.vtype == "numeric" and _possible_missing_code(cells.numbers):
        flags.append("possible_missing_code")
    flags = [f for f in _FLAG_ORDER if f in flags]
    summary = _summary(cells, n_rows, n_distinct)
    if "possible_pii" in flags:
        # A model reads the card: a personal-data column shows no value and no statistic.
        values = []
        summary = Summary(
            n_valid=summary.n_valid, n_missing=summary.n_missing, n_distinct=summary.n_distinct
        )

    listed_file_labels = bool(labels) and values_listed and any(v.label for v in values)
    codes = list(cells.user_codes)
    if cells.missing_source == "file":
        codes = loaded.user_missing.get(name, codes)
    return Variable(
        name=name,
        position=position,
        type=cells.vtype,
        label=loaded.labels.get(name),
        label_source=loaded.label_sources.get(name),
        measure=measure,
        measure_source=measure_source,
        role="none" if kind in ("identifier", "free_text") else "input",
        kind=kind,
        delimiter=delimiter,
        values=values if kind not in ("identifier", "free_text") else [],
        values_source=("file" if listed_file_labels else "code") if values else None,
        missing_values=codes,
        missing_source=cells.missing_source if codes else None,
        summary=summary,
        flags=flags,
    )


def _measure(
    name: str,
    cells: _Cells,
    kind: str,
    n_distinct: int | None,
    loaded: Loaded,
    settings: DatasetSettings,
) -> tuple[str, str]:
    if kind != "single":
        return "nominal", "code"
    if cells.text_codes or cells.vtype == "date":
        return "scale", "code"
    from_file = loaded.measures.get(name)
    if from_file and not (cells.vtype == "string" and from_file == "scale"):
        return from_file, "file"
    if cells.vtype == "numeric" and cells.numbers is not None and not cells.numbers.empty:
        integers = bool((cells.numbers % 1 == 0).all())
        if integers and (n_distinct or 0) <= settings.ordinal_max_levels:
            return "ordinal", "code"
        return "scale", "code"
    return "nominal", "code"


def profile(frame: pd.DataFrame, loaded: Loaded, settings: DatasetSettings) -> list[Variable]:
    """One ``Variable`` per column, computed over all rows."""
    return [
        _variable(position, str(name), frame.iloc[:, position], loaded, settings)
        for position, name in enumerate(frame.columns)
    ]


def repeat_gaps(variables: list[Variable]) -> list[str]:
    """A column named like an id whose values repeat means rows may not be independent."""
    return [
        f"{v.name} repeats: rows may not be independent (long or panel format); "
        "this version treats rows as independent"
        for v in variables
        if _ID_NAME.search(v.name)
        and v.kind in ("single", "free_text")
        and v.summary.n_distinct is not None
        and v.summary.n_distinct < v.summary.n_valid
    ]
