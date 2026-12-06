"""Prepare the complete-case frame of one analysis row from the table and the data card.

Numeric (scale or count) columns become float with the card's missing codes set to NaN by number, so
``-99`` also matches the cell ``-99.0``. An ordinal column of numbers that only adjusts the
model (a covariate) is a number too. Categorical columns stay text, named as the card names
their levels. The row's population filters select among the rows the analysis keeps, its closed
transforms run on the rows that remain, then the rows with a missing cell in any of the row's
variables are dropped. Under a survey design those rows leave the analysis but not the design: the
cluster and stratum of every other row of the table stay in it and score zero."""

from __future__ import annotations

import contextlib
import re
from dataclasses import dataclass

import numpy as np
import pandas as pd
from logos_contract.artifacts import (
    AnalysisFamily,
    DataCard,
    DropRows,
    IndexedExperiment,
    MissingCodes,
    RowFilter,
    Transform,
    Variable,
)
from logos_contract.artifacts.dataset import NUMERIC_MEASURES
from logos_contract.artifacts.experiment_design import PAIR_KINDS
from logos_tables.masks import number_text
from logos_tables.split import exploration_mask, mask_sha256

from logos_analysis.counts import round_count
from logos_analysis.registry import Analysis, NotComputedError
from logos_analysis.registry.survey import DomainDesign

_MERGED_LEVELS = re.compile(r"^<\d+ levels below min_cell>$")
#: The levels a binarized variable has. The event and the non-reference level default to these.
BINARY_LEVELS = ["0", "1"]


class SplitMismatch(Exception):
    """The rows of the file do not give the split the card recorded."""


@dataclass(frozen=True)
class Split:
    """The exploration mask rebuilt from the card, and its digest."""

    exploration: np.ndarray
    digest: str

    def keep(self, rows: str | None) -> np.ndarray:
        """The rows an analysis uses; a row that names none uses the confirmation rows."""
        if rows == "exploration":
            return self.exploration
        if rows == "all":
            return np.ones(len(self.exploration), dtype=bool)
        return ~self.exploration


def rebuild_split(n_rows: int, card: DataCard, table: pd.DataFrame | None = None) -> Split:
    """The split of a table of ``n_rows``; ``SplitMismatch`` when it differs from the card's. A
    split by unit is drawn from the unit column, so ``table`` must hold it."""
    if card.split is None:
        raise SplitMismatch("the card has no split")
    units = None
    if card.split.method == "by_unit":
        if table is None or card.split.unit_column not in table.columns:
            raise SplitMismatch("the file lacks the unit column of the card's split")
        units = table[card.split.unit_column]
    # a strict card shows its row count rounded; the digest below checks the true split
    rounded = card.disclosure == "strict" and round_count(n_rows) == card.n_rows
    if n_rows != card.n_rows and not rounded:
        raise SplitMismatch("the file has a different number of rows than the card")
    # a table of another length cannot tell copies; the digest below then decides
    rows = table if table is not None and len(table) == n_rows else None
    mask = exploration_mask(n_rows, card.split, units, rows)
    digest = mask_sha256(mask)
    if card.split.mask_sha256 is not None and card.split.mask_sha256 != digest:
        raise SplitMismatch("the rebuilt split differs from the card's split")
    return Split(mask, digest)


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


def _in_card_spelling(row: IndexedExperiment, variables: dict[str, Variable]) -> IndexedExperiment:
    """``row`` with the levels of its population filters, its reference level and its event level
    spelled as the card spells them. A level of a variable that a transform rewrites is left."""
    rewritten = {n for t in row.transforms for n in (*t.variables, t.into) if n}

    def levels_of(name: str) -> list[str]:
        return card_levels(variables[name]) if name in variables else []

    changes: dict[str, object] = {}
    population = [
        c.model_copy(update={"levels": [_spelled(x, levels_of(c.variable)) for x in c.levels]})
        if c.levels
        else c
        for c in row.population
    ]
    if population != row.population:
        changes["population"] = population
    for field, names in (("reference_level", row.exposure), ("event_level", row.outcome)):
        label = getattr(row, field)
        if label is None or len(names) != 1 or names[0] in rewritten:
            continue
        if (spelled := _spelled(label, levels_of(names[0]))) != label:
            changes[field] = spelled
    return row.model_copy(update=changes) if changes else row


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


def _rated_levels(variable: Variable, text: pd.Series) -> list[str]:
    """The card's levels and every whole number of the column, in numeric order."""
    found = {*card_levels(variable), *(v for v in text.dropna().unique() if _whole(v) is not None)}
    return sorted(found, key=lambda v: _whole(v) or 0)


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


def _counted_covariates(row: IndexedExperiment, variables: dict[str, Variable]) -> set[str]:
    """The covariates that enter the model as one number: an ordinal column of numbers that is
    neither the exposure nor the outcome and that no transform reads. One dummy column per
    whole number would give a rare top level its own coefficient, which separates a logistic fit,
    and the twin, whose card lists only the released range of the column, would not show it."""
    roles = {*row.outcome, *row.exposure, *(n for t in row.transforms for n in t.variables)}
    return {
        name
        for name in row.covariates
        if name not in roles
        and name in variables
        and variables[name].type == "numeric"
        and variables[name].measure == "ordinal"
    }


#: The families that fit a number as the outcome: an ordinal outcome of whole numbers is one.
_NUMERIC_OUTCOME_FAMILIES = frozenset(
    {
        AnalysisFamily.linear_regression,
        AnalysisFamily.mean_difference,
        AnalysisFamily.rank_difference,
        AnalysisFamily.anova,
        AnalysisFamily.kruskal,
        AnalysisFamily.pearson,
        AnalysisFamily.spearman,
    }
)


def _scored_outcome(row: IndexedExperiment, variables: dict[str, Variable]) -> set[str]:
    """The outcome that enters as one number: an ordinal column of numbers that a family fitting
    a number takes, when neither the exposure nor a transform reads the same column."""
    if row.family not in _NUMERIC_OUTCOME_FAMILIES:
        return set()
    read = {*row.exposure, *(n for t in row.transforms for n in t.variables)}
    return {
        name
        for name in row.outcome
        if name not in read
        and name in variables
        and variables[name].type == "numeric"
        and variables[name].measure == "ordinal"
    }


def build_analysis(
    table: pd.DataFrame,
    card: DataCard,
    row: IndexedExperiment,
    keep: np.ndarray,
    seed: int,
    steps: list[dict] | None = None,
    prepared: list[pd.DataFrame] | None = None,
    unit_column: str | None = None,
) -> Analysis:
    """The complete-case frame of ``row`` on the rows ``keep`` selects.

    A list given as ``steps`` receives the row counts of each stage in order: the part, each
    population filter (cumulative) and the complete cases, with the cells missing per variable.
    A list given as ``prepared`` receives the frame of the row's variables before the incomplete
    rows are dropped. ``unit_column`` names the column of the table whose values repeat a unit;
    the analysis then numbers the unit of each row it keeps (``Analysis.units``) when at least one
    unit has two rows among them.

    Raises ``NotComputedError``: ``missing_variable`` when the card or the file lacks a variable
    the row names, ``unsupported`` for a date variable."""
    variables = {v.name: v for v in card.variables}
    row = _in_card_spelling(row, variables)
    produced = {t.into for t in row.transforms if t.into} - set(variables)
    # the program's own variables, and the ones every design of its hypothesis must have a value
    # in (``complete_on``), which only take rows out
    # a column the card does not describe is no cell of this table (the twin of a design carries
    # the columns of that design alone, and has no incomplete row)
    shared = [
        n
        for n in row.complete_on
        if n not in row_variables(row) and n in variables and n in table.columns
    ]
    needed = {
        *(n for n in [*row_variables(row), *shared] if n not in produced),
        *(n for t in row.transforms for n in t.variables if n not in produced),
    }
    kept = table.loc[keep]
    if steps is not None:
        steps.append({"step": "part", "rows": len(kept)})
    for condition in row.population:
        kept = kept.loc[_holds(condition, kept, variables).to_numpy()]
        if steps is not None:
            steps.append({"step": f"filter {condition.variable}", "rows": len(kept)})
    for rule in row.drop_rows:
        gone = _unmeasured(rule, kept, variables)
        if gone is not None:
            kept = kept.loc[~gone.to_numpy()]
            if steps is not None:
                steps.append({"step": f"drop {rule.variable} read as missing", "rows": len(kept)})
    columns = _Columns({}, {})
    unplaced: dict[str, pd.Series] = {}
    counted = _counted_covariates(
        row.model_copy(update={"covariates": [*row.covariates, *shared]}), variables
    ) | _scored_outcome(row, variables)
    for name in sorted(needed):
        if name not in variables or name not in kept.columns:
            raise NotComputedError("missing_variable", (name,))
        variable = variables[name]
        if variable.type == "date":
            raise NotComputedError("unsupported")
        if variable.measure in NUMERIC_MEASURES or name in counted:
            columns.series[name] = _numeric_column(kept[name], variable)
        else:
            lost: list[pd.Series] = []
            columns.series[name] = _categorical_column(kept[name], variable, unplaced=lost)
            if lost:
                unplaced[name] = lost[0]
            columns.levels[name] = (
                _rated_levels(variable, columns.series[name])
                if _rated(variable)
                else card_levels(variable)
            )
    for rule in row.missing_codes:
        if rule.variable not in columns.series:
            continue
        # a code the researcher read as missing is a missing cell before any transform reads it
        coded = columns.numeric(rule.variable).isin(rule.codes)
        columns.series[rule.variable] = columns.series[rule.variable].mask(coded)
        if steps is not None:
            shown = ", ".join(number_text(c) for c in rule.codes)
            steps.append(
                {
                    "step": f"read {rule.variable} = {shown} as missing",
                    "rows": len(kept),
                    "missing": {rule.variable: int(coded.sum())},
                }
            )
    binarized: set[str] = set()
    # a row whose label a binarize neither names nor compares against is outside the comparison
    # by design (Dropout against Graduate leaves Enrolled out): it is left out as its own step,
    # never counted as a missing value. The mask is read before the transform, which may write
    # over its column.
    outside = pd.Series(False, index=kept.index)
    left_out: list[str] = []
    for transform in row.transforms:
        if lacking := tuple(n for n in transform.variables if n not in columns.series):
            raise NotComputedError("missing_variable", lacking)
        if transform.kind == "binarize" and transform.against:
            text = columns.text(transform.variables[0])
            out = text.notna() & ~text.isin([*transform.levels, *transform.against])
            if out.any():
                outside |= out.reindex(outside.index, fill_value=False)
                labels = ", ".join(sorted(str(v) for v in text[out].unique()))
                left_out.append(f"{transform.variables[0]} = {labels}")
        made = _apply(transform, columns, variables)
        if made:
            binarized.add(made)
        if steps is not None and transform.kind in PAIR_KINDS and transform.into:
            read = pd.concat([columns.numeric(n) for n in transform.variables], axis=1)
            gone = read.notna().all(axis=1) & columns.series[transform.into].isna()
            undefined = int(gone.sum())
            steps.append(
                {
                    "step": f"derive {transform.into} ({transform.kind})",
                    "rows": len(kept),
                    "missing": {transform.into: undefined},
                }
            )
    names = row_variables(row)
    if lacking := tuple(n for n in names if n not in columns.series):
        raise NotComputedError("missing_variable", lacking)
    frame = pd.DataFrame({n: columns.series[n] for n in names})
    if left_out:
        frame = frame.loc[~outside.loc[frame.index].to_numpy()]
        if steps is not None:
            steps.append(
                {
                    "step": f"leave out {'; '.join(left_out)} (not in the comparison)",
                    "rows": len(frame),
                    "missing": {},
                }
            )
    missing = {n: int(frame[n].isna().sum()) for n in names}
    if prepared is not None:
        prepared.append(frame.copy())
    dropped = _dropped_unseen(frame, row, unplaced)
    frame = frame.dropna(how="any")
    if shared:
        absent = pd.DataFrame({n: columns.series[n].isna() for n in shared}).any(axis=1)
        frame = frame.loc[~absent.loc[frame.index].to_numpy()]
    design = None
    if card.design is not None and any(
        (card.design.weight, card.design.cluster, card.design.strata)
    ):
        design_columns = _design_columns(card, variables, table)
        complete = pd.DataFrame(design_columns).notna().all(axis=1)
        frame = frame.loc[complete.loc[frame.index].to_numpy()]
        design = _design_arrays(design_columns, frame.index, table.index)
    if steps is not None:
        steps.append({"step": "complete cases", "rows": len(frame), "missing": missing})
    for name in names:
        if not pd.api.types.is_numeric_dtype(frame[name]):
            frame[name] = frame[name].astype(str).astype(object)
    levels = {n: columns.levels_of(n) for n in names if not _is_numeric(frame[n])}
    units = None
    if unit_column is not None and unit_column in table.columns:
        units = repeated_unit_codes(table[unit_column].loc[frame.index])
    return Analysis(
        row=_with_binary_defaults(row, binarized),
        frame=frame,
        levels=levels,
        seed=seed,
        design=design,
        units=units,
        unit_column=None if units is None else unit_column,
        dropped_unseen_level=dropped,
    )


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


def _dropped_unseen(
    frame: pd.DataFrame, row: IndexedExperiment, unplaced: dict[str, pd.Series]
) -> int:
    """The rows dropped only because a categorical level was unseen in the card's release (the
    card lists no merged entry to place it in): rows with no other missing cell. A column a
    transform writes carries the mask of the columns it reads."""
    if not unplaced:
        return 0
    reads: dict[str, list[str]] = {n: [n] for n in frame.columns}
    for transform in row.transforms:
        for target, sources in writes(transform):
            reads[target] = sources
    lost = pd.DataFrame(False, index=frame.index, columns=list(frame.columns))
    for name in frame.columns:
        for source in reads.get(name, [name]):
            if source in unplaced:
                lost[name] |= unplaced[source].reindex(frame.index, fill_value=False)
    gone = frame.isna()
    only_unseen = gone.any(axis=1) & lost.any(axis=1) & ~(gone & ~lost).any(axis=1)
    return int(only_unseen.sum())


def repeated_unit_codes(values: pd.Series) -> np.ndarray | None:
    """The number of the unit of each row (0 up to the units - 1; a row without a unit is a unit
    of its own), or None when no unit has two rows."""
    codes, _ = pd.factorize(values)
    missing = codes < 0
    top = int(codes.max()) + 1 if len(codes) else 0
    codes = np.where(missing, top + np.cumsum(missing) - 1, codes)
    return None if len(np.unique(codes)) == len(codes) else codes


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


def _design_columns(
    card: DataCard, variables: dict[str, Variable], kept: pd.DataFrame
) -> dict[str, pd.Series]:
    """The card's design variables on the kept rows: the weight as numbers, the cluster and the
    strata as text. An empty cell or a missing code is NaN. ``missing_variable`` when the card or
    the file lacks one; ``design_invalid`` for a weight that is not a scale variable."""
    columns: dict[str, pd.Series] = {}
    for slot, name in (
        ("weight", card.design.weight),
        ("cluster", card.design.cluster),
        ("strata", card.design.strata),
    ):
        if name is None:
            continue
        if name not in variables or name not in kept.columns:
            raise NotComputedError("missing_variable", (name,))
        variable = variables[name]
        if slot == "weight":
            if variable.measure not in NUMERIC_MEASURES:
                raise NotComputedError("design_invalid")
            columns[slot] = _numeric_column(kept[name], variable)
            continue
        text = _texts(kept[name])
        text = text.mask(text == "")
        codes = missing_codes(variable)
        if codes:
            text = text.mask(text.isin(codes))
        columns[slot] = text
    return columns


def _design_arrays(
    columns: dict[str, pd.Series], index: pd.Index, table_index: pd.Index
) -> DomainDesign:
    """The design of the rows ``index`` of the analysis, with the cluster and stratum of every
    other row of the table that has them; a part the card does not name is a weight of 1, one
    cluster per row, or one stratum. A row outside the analysis needs no weight: it scores zero."""
    n = len(index)
    labelled = {name: column for name, column in columns.items() if name != "weight"}
    placed = pd.DataFrame(labelled, index=table_index).notna().all(axis=1).to_numpy()
    outside = table_index[placed & ~table_index.isin(index)]
    rows = pd.Series(np.arange(len(table_index)).astype(str), index=table_index)
    cluster = columns.get("cluster", rows)
    strata = columns.get("strata", pd.Series("", index=table_index))
    weight = columns["weight"].loc[index].to_numpy(dtype=float) if "weight" in columns else None
    return DomainDesign(
        weight=np.ones(n) if weight is None else weight,
        cluster=cluster.loc[index].to_numpy(),
        strata=strata.loc[index].to_numpy(),
        outside_cluster=cluster.loc[outside].to_numpy(),
        outside_strata=strata.loc[outside].to_numpy(),
    )


def _with_binary_defaults(row: IndexedExperiment, binarized: set[str]) -> IndexedExperiment:
    """A binarized exposure is measured against level 0 and a binarized outcome counts level 1."""
    update: dict[str, str] = {}
    if row.reference_level is None and row.exposure and row.exposure[0] in binarized:
        update["reference_level"] = BINARY_LEVELS[0]
    if row.event_level is None and row.outcome and row.outcome[0] in binarized:
        update["event_level"] = BINARY_LEVELS[1]
    return row.model_copy(update=update) if update else row
