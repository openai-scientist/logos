"""Prepare the complete-case frame of one analysis row from the table and its declared variables.

Numeric (scale or count) columns become float with the card's missing codes set to NaN by number, so
``-99`` also matches the cell ``-99.0``. An ordinal column of numbers that only adjusts the
model (a covariate) is a number too. Categorical columns stay text, named as the card names
their levels. The row's population filters select among the rows the analysis keeps, its closed
transforms run on the rows that remain, then the rows with a missing cell in any of the row's
variables are dropped."""

from __future__ import annotations

import contextlib
import re
from dataclasses import dataclass

import numpy as np
import pandas as pd
from logos_contract.artifacts import (
    DropRows,
    IndexedExperiment,
    MissingCodes,
    RowFilter,
    Transform,
    Variable,
)
from logos_contract.artifacts.dataset import NUMERIC_MEASURES
from logos_contract.artifacts.experiment_design import PAIR_KINDS
from logos_data.masks import number_text

from logos_analysis.registry import NotComputedError

_MERGED_LEVELS = re.compile(r"^<\d+ levels below min_cell>$")
#: The levels a binarized variable has. The event and the non-reference level default to these.
BINARY_LEVELS = ["0", "1"]


# -- one column ---------------------------------------------------------------------------------


def _is_numeric(series: pd.Series) -> bool:
    return pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series)


def _code_numbers(codes: list[str]) -> list[float]:
    """The finite numbers among the codes. A code ``nan`` is a word: taken as a number it would
    match every cell of a text column that is not a number."""
    numbers = []
    for code in codes:
        try:
            number = float(code)
        except ValueError:
            continue
        if np.isfinite(number):
            numbers.append(number)
    return numbers


def missing_codes(variable: Variable) -> list[str]:
    """The codes the card declares as missing for a variable: its user-missing codes and the
    values its labels mark as missing."""
    return [*variable.missing_values, *(v.value for v in variable.values if v.missing)]


def _texts(series: pd.Series) -> pd.Series:
    """The cells as stripped text (a stored number ``7.0`` is ``7``); a missing cell is NaN."""
    if _is_numeric(series):
        mapping = {u: number_text(float(u)) for u in series.dropna().unique()}
        return series.map(mapping).astype(object)

    def cell(x: object) -> object:
        return np.nan if pd.isna(x) else str(x).strip()

    cells = series.to_numpy(dtype=object)
    present = ~pd.isna(cells)
    found = cells[present]
    if pd.api.types.infer_dtype(found, skipna=False) in ("string", "empty"):
        # a column of text: the missing cells found at once, then one strip per distinct cell
        out = np.full(len(cells), np.nan, dtype=object)
        if len(found):
            where, distinct = pd.factorize(found)
            out[present] = np.array([str(x).strip() for x in distinct], dtype=object)[where]
        return pd.Series(out, index=series.index, name=series.name, dtype=object)
    return series.map(cell).astype(object)


def card_bounds(variable: Variable) -> tuple[float | None, float | None] | None:
    """The bounds a numeric ``reverse`` recodes between: the lowest and highest code of a scale a
    codebook or the researcher declared, without its missing codes: the same for every part of the
    table. A file's value labels are not one: the profile lists only the codes the rows hold, so a
    rare end of the scale is missing from them. None when no scale is declared (the extremes of
    the cells are the rows' own, and differ between parts); the observed cells are then used and
    the transform learns its bounds from the rows."""
    if variable.values_source not in ("codebook", "researcher"):
        return None
    codes: list[float] = []
    for value in card_levels(variable):
        try:
            codes.append(float(value))
        except ValueError:
            return None
    return (min(codes), max(codes)) if codes else None


def card_levels(variable: Variable) -> list[str]:
    """The levels in the card's order, without the missing codes and the merged entry."""
    return [v.value for v in variable.values if not v.missing and not _MERGED_LEVELS.match(v.value)]


def merged_label(variable: Variable) -> str | None:
    """The card's entry that stands for the levels it merged, or None when it lists none."""
    for entry in variable.values:
        if _MERGED_LEVELS.match(entry.value):
            return entry.value
    return None


def _short(label: str) -> str:
    """A number written as text in its short form (``12.0`` is ``12``); other text as it is."""
    try:
        return number_text(float(label))
    except (ValueError, OverflowError):
        return label


def _spelled(label: str, levels: list[str]) -> str:
    """``label`` as the card spells the whole number it names: a program written from the real
    table's labels (``12.0``) names the same level on a twin whose cells say ``12``."""
    if label in levels:
        return label
    short = _short(label)
    return next((level for level in levels if _short(level) == short), label)


def _numeric_column(series: pd.Series, variable: Variable) -> pd.Series:
    if _is_numeric(series):
        numbers = series.astype(float)
        blank = series.isna()
    else:
        text = _texts(series)
        blank = text.isna() | (text == "")
        numbers = pd.to_numeric(text, errors="coerce").astype(float)
    wanted = _code_numbers(missing_codes(variable))
    if wanted:
        numbers = numbers.mask(numbers.isin(wanted))
    numbers = numbers.mask(~np.isfinite(numbers))
    if variable.blank_means is not None:
        with contextlib.suppress(ValueError):  # a blank that means text leaves a number blank
            numbers = numbers.mask(blank, float(variable.blank_means))
    return numbers


def _whole(value: str) -> int | None:
    try:
        number = float(value)
    except ValueError:
        return None
    return int(number) if number.is_integer() else None


def _rated(variable: Variable) -> bool:
    """An ordinal numeric column whose card lists whole numbers as its levels (a 0-10 rating). The
    card of a release lists only the released range; on the table every whole number is a score."""
    levels = card_levels(variable)
    return (
        variable.type == "numeric"
        and variable.measure == "ordinal"
        and bool(levels)
        and all(_whole(v) is not None for v in levels)
    )


def _categorical_column(
    series: pd.Series,
    variable: Variable,
    *,
    place_unlisted: bool = True,
    unplaced: list[pd.Series] | None = None,
) -> pd.Series:
    """The cells as text, with missing codes removed and number aliases of a level resolved.
    ``place_unlisted`` then gives each level the card does not list its place in the analysis; a
    list given as ``unplaced`` receives the mask of the rows whose level it could not place."""
    text = _texts(series)
    blank = text.isna() | (text == "")
    text = text.mask(blank)
    codes = missing_codes(variable)
    if codes:
        coded = text.isin(codes)
        numbers = _code_numbers(codes)
        if numbers:
            coded = coded | pd.to_numeric(text, errors="coerce").isin(numbers)
        text = text.mask(coded)
    if variable.blank_means is not None:
        text = text.mask(blank, variable.blank_means)
    levels = set(card_levels(variable))
    if levels:
        mapping = {}
        for value in text.dropna().unique():
            if value in levels:
                continue
            try:
                alias = number_text(float(value))
            except ValueError:
                continue
            if alias in levels:
                mapping[value] = alias
        if mapping:
            text = text.replace(mapping)
        if not place_unlisted:
            return text
        # A level the card does not list was merged into the card's rare-levels entry (when it
        # has one); without that entry the row cannot be placed and is dropped. A whole number of
        # a rated column is a score outside the released range, not an unknown level.
        unlisted = text.notna() & ~text.isin(levels)
        if _rated(variable):
            scores = text.map(_whole, na_action="ignore")
            scored = unlisted & scores.notna()
            text = text.mask(scored, scores.map(lambda n: str(int(n)), na_action="ignore"))
            unlisted &= ~scored
        if unplaced is not None and merged_label(variable) is None and unlisted.any():
            unplaced.append(unlisted)
        text = text.mask(unlisted, merged_label(variable))
    return text


@dataclass
class _Columns:
    """The prepared columns of a row: numbers or text, and the level order of each text column."""

    series: dict[str, pd.Series]
    levels: dict[str, list[str]]

    def numeric(self, name: str) -> pd.Series:
        column = self.series[name]
        if pd.api.types.is_numeric_dtype(column):
            return column.astype(float)
        # a rated column keeps its labels as text; when every label is a number (a 0-10 rating)
        # those numbers are its scores; the merged rare-levels label stands for numeric levels
        # that the release hid, so its rows have no score
        column = column.mask(column.astype("string").str.match(_MERGED_LEVELS).fillna(False))
        parsed = pd.to_numeric(column, errors="coerce")
        if parsed[column.notna()].isna().any():
            raise NotComputedError("levels")
        return parsed.astype(float)

    def text(self, name: str) -> pd.Series:
        column = self.series[name]
        return _texts(column) if _is_numeric(column) else column

    def levels_of(self, name: str) -> list[str]:
        if name in self.levels:
            return self.levels[name]
        return sorted(self.text(name).dropna().unique())


# -- transforms ---------------------------------------------------------------------------------


def writes(transform: Transform) -> list[tuple[str, list[str]]]:
    """What ``transform`` writes, as ``_apply`` runs it: one (written name, columns read) pair per
    column written, in the order of its variables. A transform of one column writes ``into`` or
    changes the column in place; one of several columns changes each in place, except a scale,
    which writes ``into`` from all of them (none without ``into``). ``collapse`` and ``binarize``
    read the first variable only."""
    names = transform.variables
    if transform.kind in ("scale_sum", "scale_mean", "at_least", *PAIR_KINDS):
        return [(transform.into, list(names))] if transform.into else []
    if transform.kind in ("collapse", "binarize"):
        return [(transform.into or names[0], names[:1])]
    single = len(names) == 1
    return [((transform.into if single and transform.into else name), [name]) for name in names]


def _apply(transform: Transform, columns: _Columns, variables: dict[str, Variable]) -> str | None:
    """Run one transform on ``columns``; returns the name of a binarized output."""
    names = transform.variables
    kind = transform.kind
    written = [target for target, _ in writes(transform)]
    if kind == "reverse":
        for name, target in zip(names, written, strict=True):
            if _is_numeric(columns.series[name]):
                observed = columns.numeric(name)
                bounds = card_bounds(variables[name]) if name in variables else None
                low, high = bounds if bounds is not None else (observed.min(), observed.max())
                columns.series[target] = low + high - observed
                columns.levels.pop(target, None)
            else:
                if name not in variables:  # no card: the order of the levels is not known
                    raise NotComputedError("levels")
                order = columns.levels_of(name)
                mapping = dict(zip(order, reversed(order), strict=True))
                columns.series[target] = columns.text(name).map(mapping)
                columns.levels[target] = order
    elif kind == "collapse":
        name = names[0]
        merged = "+".join(transform.levels)
        order = columns.levels_of(name)
        text = columns.text(name)
        out = text.where(~text.isin(transform.levels), merged)
        collapsed: list[str] = []
        for level in order:
            label = merged if level in transform.levels else level
            if label not in collapsed:
                collapsed.append(label)
        target = written[0]
        columns.series[target] = out
        columns.levels[target] = collapsed
    elif kind == "binarize":
        name = names[0]
        text = columns.text(name)
        out = text.where(text.isna(), np.where(text.isin(transform.levels), "1", "0"))
        if transform.against:
            # a row of a label neither named nor compared against is left out of the comparison
            out = out.where(text.isin([*transform.levels, *transform.against]))
        target = written[0]
        columns.series[target] = out
        columns.levels[target] = list(BINARY_LEVELS)
        return target
    elif kind in ("scale_sum", "scale_mean"):
        if not written:
            raise NotComputedError("unsupported")
        target = written[0]
        if transform.scores:
            columns.series[target] = columns.text(names[0]).map(transform.scores)
        else:
            parts = pd.concat([columns.numeric(n) for n in names], axis=1)
            total = parts.sum(axis=1, skipna=False)
            columns.series[target] = total / len(names) if kind == "scale_mean" else total
        columns.levels.pop(target, None)
    elif kind in PAIR_KINDS:
        if not written:
            raise NotComputedError("unsupported")
        first, second = (columns.numeric(n) for n in names)
        if kind == "ratio":
            # a row with a 0 divisor has no ratio: it is left empty, not made infinite
            result = (first / second.where(second != 0)).where(np.isfinite)
        else:
            result = first - second if kind == "difference" else first * second
        columns.series[written[0]] = result
        columns.levels.pop(written[0], None)
    elif kind == "log":
        for name, target in zip(names, written, strict=True):
            values = columns.numeric(name)
            columns.series[target] = np.log(values.where(values > 0))
            columns.levels.pop(target, None)
    elif kind == "at_least":
        values = columns.numeric(names[0])
        # 1 at or above the cut the plan fixed, 0 below it; an empty cell stays empty
        columns.series[written[0]] = (values >= transform.cut).astype(float).where(values.notna())
        columns.levels.pop(written[0], None)
    elif kind == "zscore":
        for name, target in zip(names, written, strict=True):
            values = columns.numeric(name)
            spread = values.std(ddof=1)
            columns.series[target] = (
                (values - values.mean()) / spread
                if spread and np.isfinite(spread)
                else values * np.nan
            )
            columns.levels.pop(target, None)
    return None


def derive(table: pd.DataFrame, steps: list[Transform]) -> pd.DataFrame:
    """``table`` with the columns that ``steps`` make from its numeric columns, each step run as
    an analysis frame runs it, so a runner and a program make one column alike. A ratio over 0 is
    empty, not infinite. There is no card here: a ``binarize`` or ``collapse`` is made from the
    levels it names, a numeric ``reverse`` recodes between the lowest and highest value of the
    table, and a ``reverse`` of a text column is not made (its level order is the card's).

    Raises ``NotComputedError``: ``missing_variable`` when a step reads a column the table lacks,
    ``levels`` when a numeric step reads a value that is not a number, or a text column is
    reversed."""
    columns = _Columns({str(n): table[n] for n in table.columns}, {})
    for step in steps:
        if lacking := tuple(n for n in step.variables if n not in columns.series):
            raise NotComputedError("missing_variable", lacking)
        _apply(step, columns, {})
    return pd.DataFrame(columns.series, index=table.index)


def _bare_variable(name: str, series: pd.Series, declared: list[str]) -> Variable:
    """The card of a column the runner has no card for: a number when every filled cell is one,
    text otherwise, with the codes the data card declares missing. The file's numbers arrive as
    text, so a column is a number by its values."""
    text = _texts(series)
    filled = text.dropna()
    filled = filled[filled != ""]
    numeric = _is_numeric(series) or bool(
        len(filled) and pd.to_numeric(filled, errors="coerce").notna().all()
    )
    return Variable(
        name=name,
        position=0,
        type="numeric" if numeric else "string",
        measure="scale" if numeric else "nominal",
        measure_source="code",
        missing_values=list(declared),
        summary={"n_valid": None, "n_missing": None},  # type: ignore[arg-type]
    )


def prepare_part(
    part: pd.DataFrame,
    *,
    population: list[RowFilter],
    drop_rows: list[DropRows],
    declared_missing: dict[str, list[str]],
    missing_rules: list[MissingCodes],
    steps: list[Transform],
    complete_on: list[str],
    keep: list[str],
) -> tuple[pd.DataFrame, dict[str, int]]:
    """The rows of one part prepared as an analysis frame prepares them, in the same order: the
    population filters (each on the rows the earlier ones left), the rows read as unmeasured, the
    cells a declared code or a program's rule reads as missing, the derived columns of ``steps``
    (made from this part's rows alone, so a z-score never reads another part), then the rows with
    a missing cell in any of ``complete_on`` dropped. The result holds ``keep`` and, per derived
    column, the cells empty before the complete cases were taken.

    Raises ``NotComputedError``: ``missing_variable`` when a step reads a column the part lacks,
    ``unsupported`` for a filter on a date, ``levels`` when a number is read from text."""
    made = {t for step in steps for t, _ in writes(step) if t not in step.variables}
    read = {
        *(c.variable for c in population),
        *(n for rule in drop_rows for n in (rule.variable, *rule.when_above)),
        *(r.variable for r in missing_rules),
        *(n for step in steps for n in step.variables),
        *complete_on,
        *keep,
    } - made
    if lacking := tuple(sorted(n for n in read if n not in part.columns)):
        raise NotComputedError("missing_variable", lacking)
    variables = {n: _bare_variable(n, part[n], declared_missing.get(n, [])) for n in sorted(read)}
    kept = part
    for condition in population:
        kept = kept.loc[_holds(condition, kept, variables).to_numpy()]
    for rule in drop_rows:
        gone = _unmeasured(rule, kept, variables)
        if gone is not None:
            kept = kept.loc[~gone.to_numpy()]
    columns = _Columns({}, {})
    for name in sorted(read):
        variable = variables[name]
        columns.series[name] = (
            _numeric_column(kept[name], variable)
            if variable.measure in NUMERIC_MEASURES
            else _categorical_column(kept[name], variable)
        )
    for rule in missing_rules:
        coded = columns.numeric(rule.variable).isin(rule.codes)
        columns.series[rule.variable] = columns.series[rule.variable].mask(coded)
    for step in steps:
        if lacking := tuple(n for n in step.variables if n not in columns.series):
            raise NotComputedError("missing_variable", lacking)
        _apply(step, columns, {})
    empty = {name: int(columns.series[name].isna().sum()) for name in sorted(made)}
    frame = pd.DataFrame(columns.series, index=kept.index)
    absent = frame[list(dict.fromkeys(complete_on))].isna().any(axis=1) if complete_on else None
    if absent is not None:
        frame = frame.loc[~absent.to_numpy()]
    return frame[list(dict.fromkeys(keep))].reset_index(drop=True), empty


# -- the analysis -------------------------------------------------------------------------------


def row_variables(row: IndexedExperiment) -> list[str]:
    return list(dict.fromkeys([*row.outcome, *row.exposure, *row.covariates]))


def _unmeasured(
    rule: DropRows, kept: pd.DataFrame, variables: dict[str, Variable]
) -> pd.Series | None:
    """Which rows hold the value the researcher read as unmeasured: ``rule.variable`` equal to
    ``rule.value`` where any of the ``when_above`` columns is above 0. None when the card or the
    table lacks one of the columns (the twin of a design carries the columns of that design
    alone and the rule has no row to find there)."""
    names = [rule.variable, *rule.when_above]
    if any(n not in variables or n not in kept.columns for n in names):
        return None
    if any(variables[n].type == "date" for n in names):
        raise NotComputedError("unsupported")
    value = _numeric_column(kept[rule.variable], variables[rule.variable])
    earlier = pd.DataFrame(
        {n: _numeric_column(kept[n], variables[n]) > 0 for n in rule.when_above}
    ).any(axis=1)
    return (value == rule.value) & earlier


def _holds(condition: RowFilter, kept: pd.DataFrame, variables: dict[str, Variable]) -> pd.Series:
    """Which of the rows satisfy one population filter; a missing cell fails it.

    Raises ``NotComputedError``: ``missing_variable`` when the card or the file lacks the
    variable, ``unsupported`` for a date variable."""
    name = condition.variable
    if name not in variables or name not in kept.columns:
        raise NotComputedError("missing_variable", (name,))
    variable = variables[name]
    if variable.type == "date":
        raise NotComputedError("unsupported")
    if condition.levels:
        if variable.measure in NUMERIC_MEASURES:
            text = _texts(_numeric_column(kept[name], variable))
            return text.isin({_short(x) for x in condition.levels})
        # A plan's population names real levels, and the release behind the card may have
        # hidden some of them as rare; those rows stay in the stated population.
        text = _categorical_column(kept[name], variable)
        named = _categorical_column(kept[name], variable, place_unlisted=False)
        return text.isin(condition.levels) | named.isin(condition.levels)
    numbers = _numeric_column(kept[name], variable)
    inside = numbers.notna()
    if condition.min is not None:
        inside &= numbers >= condition.min
    if condition.max is not None:
        inside &= numbers <= condition.max
    return inside
