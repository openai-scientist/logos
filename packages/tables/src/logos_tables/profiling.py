"""Profile every column with code: storage type, kind, measure, values, missing codes, summary.

Everything is vectorised pandas over all rows. Nothing here reads a model; the data card says
which attributes came from the file and which from these rules (``*_source``).
"""

from __future__ import annotations

import re
from typing import Any

import numpy as np
import pandas as pd
from logos_contract.artifacts import Summary, ValueLabel, Variable
from logos_contract.artifacts.dataset import NUMERIC_MEASURES
from logos_contract.handoff_dataset import MEASURE_ASSUMED, OUTSIDE_SCOPE, SCALE_OUTSIDE

from logos_tables.masks import (
    Cells,
    column_cells,
    number_text,
    settled_mask,
    valid_mask,
)
from logos_tables.numeric_anomalies import holds_suspect_code
from logos_tables.options import ProfileOptions
from logos_tables.reading import Loaded
from logos_tables.scales import Scale, read_scale

# id, uuid or key as a whole token: "ID", "user_id", "ResponseId"; not "Paid", "valid", "Android".
_ID_NAME = re.compile(r"(?i:(?:^|_)(?:id|uuid|key))$|[a-z](?:Id|ID)$")
_PII_NAME = re.compile(r"(?i)e-?mail|phone|address|(?<![a-z])ip(?![a-z])")
# A column that is named as a name hides its values: showing a person's name is the harm, hiding
# the levels of a treatment is not. Only a name of a known harmless thing (a file, a site, a drug)
# is hidden when most of its values differ, as a person's names do.
_WORDS = re.compile(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+")
_NAME_WORDS = frozenset(("nm", "nombre"))
_HARMLESS = frozenset(
    (
        "file", "host", "sheet", "table", "column", "variable", "domain", "path", "class", "group",
        "treatment", "site", "drug", "product", "brand", "category", "medication", "country",
        "city", "region", "school", "hospital", "clinic", "department", "study", "project",
        "item", "scale", "arm", "city", "state", "company", "species", "test", "method",
    )
)  # fmt: skip
_NAME_DISTINCT_SHARE = 0.2
_EMAIL = r"^[^@\s]+@[^@\s]+\.[^@\s]+$"
_PHONE = r"^\+?[\d\s().-]{9,}$"
_URL = r"^(?:https?://|www\.)\S+$"
_PII_SAMPLE = 200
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
    OUTSIDE_SCOPE,
    MEASURE_ASSUMED,
    SCALE_OUTSIDE,
    "numeric_with_text_codes",
    "possible_missing_code",
    "possible_weight",
    "possible_cluster",
    "possible_strata",
    "date",
)
_WEIGHT_NAME = re.compile(r"(?i)(^|_)(w|wt|wgt|weight|pweight|finalwt|perwt)\d*($|_)")
_CLUSTER_NAME = re.compile(r"(?i)(psu|cluster|clust|school|village|household|hh_?id)")
_STRATA_NAME = re.compile(r"(?i)strat")
_STRATA_MAX_LEVELS = 100
# A text column with more levels than a list can show is open-ended when this share of its cells
# lies beyond the listable levels, the typical level there has fewer than ``min_cell`` rows, and
# those cells average this many words.
_OPEN_TAIL_SHARE = 0.2
_OPEN_WORDS = 2
_MEASURE_ASSUMED_MIN_LEVELS = 3  # two levels are the same on every scale
_EVEN_RUNS = 2.0  # most times the rows of a common value may outnumber those of a rare one
_TAIL_PERCENTILES = (1, 99)


def summary_floor(min_cell: int) -> int:
    """Fewest valid rows for which statistics leave the profile. Below it the mean, quartiles and
    extremes are one or two rows each. Twice ``min_cell``: the usual rule of ten units for a cell,
    where ``min_cell`` is the provider's own, smaller choice."""
    return 2 * min_cell


def merged_value(k: int) -> str:
    """The one entry that stands for the levels too rare to list by text."""
    return f"<{k} levels below min_cell>"


def is_merged(value: str) -> bool:
    return value.startswith("<") and value.endswith(" levels below min_cell>")


def _significant(value: float) -> float:
    return float(f"{value:.6g}")


def _possible_missing_code(numbers: pd.Series | None) -> bool:
    """A column that holds a value a missing-code finding would name: a shared value at an end far
    from the rest (``-99``, ``9999``), a short row of nines or 97/98 above the rest, or a 0 below
    every other value. Only a candidate: the data dictionary and the researcher say what it is."""
    return numbers is not None and len(numbers) >= 4 and holds_suspect_code(numbers)


def _possible_weight(name: str, cells: Cells) -> bool:
    """A numeric column named like a survey weight whose every valid cell is positive."""
    numbers = cells.numbers
    if cells.vtype != "numeric" or numbers is None or numbers.empty:
        return False
    return bool(_WEIGHT_NAME.search(name) and (numbers > 0).all())


def _summary(cells: Cells, n_rows: int, n_distinct: int | None, floor: int) -> Summary:
    base: dict[str, Any] = {
        "n_valid": cells.n_valid,
        "n_missing": n_rows - cells.n_valid,
        "n_distinct": n_distinct,
    }
    numbers = cells.numbers
    if numbers is not None:
        base["n_zero"] = int((numbers == 0).sum())
    if numbers is None or numbers.empty or len(numbers) < floor:
        return Summary(**base)
    return Summary(**base, **number_statistics(numbers))


def number_statistics(numbers: pd.Series) -> dict[str, float | None]:
    """The statistics a card shows of ``numbers``, at least one, to six significant figures."""
    q25, median, q75 = np.percentile(numbers.to_numpy(), [25, 50, 75])
    sd = float(numbers.std(ddof=1)) if len(numbers) > 1 else None
    return {
        "mean": _significant(float(numbers.mean())),
        "sd": None if sd is None else _significant(sd),
        "min": _significant(float(numbers.min())),
        "p25": _significant(float(q25)),
        "median": _significant(float(median)),
        "p75": _significant(float(q75)),
        "max": _significant(float(numbers.max())),
    }


def number_tails(numbers: pd.Series) -> tuple[float, float]:
    """The 1st and 99th percentile of ``numbers``, at least one, to six significant figures: what
    the ``standard`` disclosure level shows in place of the minimum and the maximum."""
    low, high = np.percentile(numbers.to_numpy(), _TAIL_PERCENTILES)
    return _significant(float(low)), _significant(float(high))


def summarize(column: pd.Series, v: Variable, loaded: Loaded, settings: ProfileOptions) -> Summary:
    """The variable's summary over the rows its card settles as valid, rounded as ``_summary``
    does; it follows a change of the card's missing values."""
    cells = column_cells(column, v.name, loaded, settings)
    settled = settled_mask(column, v, valid_mask(column, v.name, loaded, settings))
    numbers = None if cells.numbers is None else cells.numbers[settled.reindex(cells.numbers.index)]
    text = None if cells.text is None else cells.text[settled.reindex(cells.text.index)]
    distinct = (
        None
        if cells.vtype == "date"
        else int(sum(p.nunique() for p in (numbers, text) if p is not None))
    )
    chosen = Cells(cells.vtype, int(settled.sum()), numbers=numbers, text=text)
    return _summary(chosen, len(column), distinct, summary_floor(settings.min_cell))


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


def _is_identifier(name: str, cells: Cells, n_rows: int, n_distinct: int) -> bool:
    if cells.n_valid != n_rows or n_distinct != n_rows or n_rows == 0:
        return False
    if _ID_NAME.search(name):
        return True
    numbers = cells.numbers
    if cells.vtype != "numeric" or numbers is None:
        return False
    return bool((numbers % 1 == 0).all() and numbers.max() - numbers.min() + 1 == n_rows)


def _open_ended(cells: Cells, n_distinct: int, settings: ProfileOptions) -> bool:
    """A text column too wide to list whose answers mostly stand alone: a large share of the cells
    lies beyond the ``max_levels`` most frequent levels, those levels are mostly held by fewer than
    ``min_cell`` rows each, and the cells are several words long. Common answers such as "none" do
    not hide it behind a low share of distinct values; a wide category of short labels has levels
    with many rows each."""
    text = cells.text
    if text is None or n_distinct <= settings.max_levels:
        return False
    tail = text.value_counts().iloc[settings.max_levels :]
    if tail.sum() < _OPEN_TAIL_SHARE * cells.n_valid or tail.median() >= settings.min_cell:
        return False
    words = tail.index.to_series().str.count(r"\s+") + 1
    return bool((words * tail).sum() / tail.sum() >= _OPEN_WORDS)


def _name_column(name: str, cells: Cells, n_distinct: int | None) -> bool:
    """Whether ``name`` says the column holds names: a word that is ``name``, ``nm``, ``nombre`` or
    ends in ``name`` (``fname``, ``studentname``). The column is hidden unless the word before it
    is a harmless thing (``site_name``, ``filename``), which hides only when at least a fifth of the
    values differ."""
    words = [w.lower() for w in _WORDS.findall(name)]
    for i, w in enumerate(words):
        if w in _NAME_WORDS or w.endswith("name"):
            stem = w[:-4] if w.endswith("name") else ""
            before = stem or (words[i - 1] if i else "")
            if before not in _HARMLESS:
                return True
            return bool(
                n_distinct and cells.n_valid and n_distinct / cells.n_valid >= _NAME_DISTINCT_SHARE
            )
    return False


def _pii(name: str, cells: Cells, n_distinct: int | None) -> bool:
    if _PII_NAME.search(name) or _name_column(name, cells, n_distinct):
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
    counts: pd.Series, labels: dict[str, str], settings: ProfileOptions, numeric: bool
) -> list[ValueLabel]:
    """The levels with at least ``min_cell`` rows, by text; the rarer ones as one merged entry.

    The merged entry stands for at least ``min_cell`` rows: when the rare levels hold fewer, the
    smallest listed level joins them, so no rare level's size is the total less the listed
    counts."""
    shown = counts[counts >= settings.min_cell].head(settings.max_levels)
    rare = int((counts < settings.min_cell).sum())
    rare_rows = int(counts[counts < settings.min_cell].sum())
    while 0 < rare_rows < settings.min_cell and not shown.empty:
        smallest = shown[shown == shown.min()].index[-1]
        rare_rows += int(shown[smallest])
        rare += 1
        shown = shown.drop(smallest)
    values = []
    for key, count in shown.items():
        value = number_text(key) if numeric else str(key)
        values.append(ValueLabel(value=value, label=labels.get(value), count=int(count)))
    if rare:
        values.append(ValueLabel(value=merged_value(rare), count=None))
    return values


def _missing_values(
    cells: Cells, labels: dict[str, str], settings: ProfileOptions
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
    position: int, name: str, series: pd.Series, loaded: Loaded, settings: ProfileOptions
) -> Variable:
    n_rows = len(series)
    cells = column_cells(series, name, loaded, settings)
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
        elif n_distinct > max(50, 0.5 * cells.n_valid) or _open_ended(cells, n_distinct, settings):
            kind = "free_text"
            flags.append(OUTSIDE_SCOPE)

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
        flags.append(OUTSIDE_SCOPE)

    measure, measure_source = _measure(name, cells, kind, n_distinct, loaded, settings)
    if (
        kind == "single"
        and measure == "ordinal"
        and measure_source == "code"
        and (n_distinct or 0) >= _MEASURE_ASSUMED_MIN_LEVELS
    ):
        flags.append(MEASURE_ASSUMED)  # whole-number levels may be codes of a nominal scale

    scale = _label_scale(cells, kind, measure, measure_source)
    if scale is not None:
        measure, measure_source = "ordinal", "code"
        if scale.outside:
            flags.append(SCALE_OUTSIDE)

    if kind == "single" and cells.vtype != "date":
        if cells.text_codes:
            values = _value_labels(_ranked(cells.text.value_counts()), labels, settings, False)
            values_listed = True
        elif cells.vtype == "numeric" and (measure not in NUMERIC_MEASURES or labels):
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
            if scale is not None:
                # an ordered scale lists its levels lowest first, the answers outside it last
                counts = counts.reindex([x for x in (*scale.order, *scale.outside) if x in counts])
            if len(counts) > settings.max_levels:
                flags.append("many_levels")
            else:
                values = _value_labels(counts, labels, settings, numeric=False)
                if scale is not None:
                    values = [
                        v.model_copy(update={"missing": True}) if v.value in scale.outside else v
                        for v in values
                    ]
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
    if _pii(name, cells, n_distinct):
        flags.append("possible_pii")
    if cells.vtype == "numeric" and _possible_missing_code(cells.numbers):
        flags.append("possible_missing_code")
    if _possible_weight(name, cells):
        flags.append("possible_weight")
    if _CLUSTER_NAME.search(name) and 2 <= (n_distinct or 0) <= n_rows / 2:
        flags.append("possible_cluster")
    if _STRATA_NAME.search(name) and 2 <= (n_distinct or 0) <= _STRATA_MAX_LEVELS:
        flags.append("possible_strata")
    flags = [f for f in _FLAG_ORDER if f in flags]
    summary = _summary(cells, n_rows, n_distinct, summary_floor(settings.min_cell))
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


def _label_scale(cells: Cells, kind: str, measure: str, measure_source: str) -> Scale | None:
    """The order the labels of a text column name by themselves, for a single-answer text column
    that is nominal by code. A measure the file states, and a column of numbers, are left alone."""
    if (
        kind != "single"
        or cells.vtype != "string"
        or cells.text_codes
        or (measure, measure_source) != ("nominal", "code")
    ):
        return None
    return read_scale(list(cells.text.value_counts().index))


def _numbers_the_file(numbers: pd.Series) -> bool:
    """True when whole numbers climb through the file by one step size and the values hold about
    as many rows each: a position or a period in the order of the file. A running total climbs by
    uneven steps, and in a file sorted by a count the rows pile up around its usual values."""
    if not numbers.is_monotonic_increasing:
        return False
    if numbers.drop_duplicates().diff().dropna().nunique() != 1:
        return False
    rare, common = np.percentile(numbers.value_counts().to_numpy(), [25, 75])
    return bool(common <= _EVEN_RUNS * rare)


def _measure(
    name: str,
    cells: Cells,
    kind: str,
    n_distinct: int | None,
    loaded: Loaded,
    settings: ProfileOptions,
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
        from_start = float(cells.numbers.min()) in (0.0, 1.0)
        if integers and from_start and not _numbers_the_file(cells.numbers):
            return "count", "code"  # whole numbers from 0 or 1 with many values: a count
        return "scale", "code"
    return "nominal", "code"


def profile(frame: pd.DataFrame, loaded: Loaded, settings: ProfileOptions) -> list[Variable]:
    """One ``Variable`` per column, computed over all rows."""
    return [
        _variable(position, str(name), frame.iloc[:, position], loaded, settings)
        for position, name in enumerate(frame.columns)
    ]


def is_id_name(name: str) -> bool:
    """True when a column name reads as an id, a uuid or a key."""
    return _ID_NAME.search(name) is not None


def _repeating_ids(variables: list[Variable]) -> list[Variable]:
    return [
        v
        for v in variables
        if _ID_NAME.search(v.name)
        and v.kind in ("single", "free_text")
        and v.summary.n_distinct is not None
        and v.summary.n_distinct < v.summary.n_valid
    ]


def repeat_gaps(variables: list[Variable]) -> list[str]:
    """A column named like an id whose values repeat means rows may not be independent."""
    return [
        f"{v.name} repeats: rows may not be independent (long or panel format); "
        "the linear and logistic regressions cluster their standard errors by it; the other "
        "families treat rows as independent"
        for v in _repeating_ids(variables)
    ]


def repeated_units(variables: list[Variable]) -> list[dict[str, int | str]]:
    """Each id-named column whose values repeat, with its number of units and valid rows."""
    return [
        {"column": v.name, "n_units": int(v.summary.n_distinct or 0), "n_rows": v.summary.n_valid}
        for v in _repeating_ids(variables)
    ]
