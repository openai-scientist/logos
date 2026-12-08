"""The computations over one table that a stage asks for, run where the table is: in the
engine for a file on the Platform, on the researcher's runner for a file that stays on their
machine. Both run this module, so a table gives the same answers wherever it lives.

Each operation takes the table (empty cells and missing tokens already missing, the cleaning
recipe already applied when the ask carries one) and its arguments, and returns aggregates only:
counts, shares, hashes, column names and level labels. No row and no cell value of a single row
leaves an operation."""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from typing import Any

import numpy as np
import pandas as pd
from logos_contract.jobs import TableAsk, TableCall, TableRecipe
from pydantic import BaseModel, Field

from logos_tables.association import association_scan
from logos_tables.blind import leakage_screen
from logos_tables.blind_review import (
    balance,
    marginals,
    missing_by,
    positivity,
    reliability,
    sparsity,
)
from logos_tables.checks import DataCheck, order_candidates, run_check
from logos_tables.collinearity import collinearity
from logos_tables.covariate_screen import covariate_screen
from logos_tables.cross_rules import cross_rule_candidates
from logos_tables.dominance import EXPLORATION, EXPLORATION_ONLY, dominance
from logos_tables.harmonise import is_numeric, level_set, overlap_share, range_overlap
from logos_tables.implication import partial_association
from logos_tables.imputation import ImputationError, sensitivity
from logos_tables.keys import key_report
from logos_tables.leads import lead_scan
from logos_tables.masks import (
    TOKEN_ANOMALY,
    TOKEN_ATTR,
    TOKEN_DOUBT_ATTR,
    as_missing,
    coded_cells,
)
from logos_tables.numeric_anomalies import (
    extreme_values,
    mixed_units,
    near_copies,
    scale_shifts,
    suspect_codes,
    unit_breaks,
)
from logos_tables.profiling import number_statistics, number_tails, summary_floor
from logos_tables.quality import (
    DEFAULT_MIN_FILLED_SHARE,
    names_small,
    profile_quality,
    text_variants,
)
from logos_tables.recipe import RecipeError, RecipeStep, apply_recipe, frame_hash, kept_words
from logos_tables.relations import (
    UNKNOWN_COLUMN,
    MissingUnit,
    Rows,
    _numbers,
    _part_rows,
    relations,
)
from logos_tables.screening import screening
from logos_tables.split import (
    LEGACY_COPY_RULE,
    PART_NAMES,
    mask_digest,
    parts_shared,
    split_labels,
)
from logos_tables.unit_icc import unit_icc

Answer = dict[str, Any]


def stored(frame: pd.DataFrame) -> pd.DataFrame:
    """``frame`` as the engine stores it (Parquet), so a table read on a runner has the same
    dtypes, and so the same hashes, as the table the engine reads back."""
    return pd.read_parquet(BytesIO(frame.to_parquet()))


def cleaned(frame: pd.DataFrame, recipe: TableRecipe) -> pd.DataFrame:
    """The table with the recipe applied; ``RecipeError`` when a step cannot apply."""
    try:
        steps = [RecipeStep.model_validate(s) for s in recipe.steps]
        checks = {c.id: c for c in (DataCheck.model_validate(x) for x in recipe.checks)}
        return apply_recipe(frame, steps, checks)
    except RecipeError:
        raise
    except (ValueError, KeyError, TypeError) as exc:
        # pandas' own message may quote a cell; only the kind of error leaves, named by its
        # base class so that a subclass of a library does not show
        kind = next(k for k in (KeyError, TypeError, ValueError) if isinstance(exc, k))
        raise RecipeError(kind.__name__) from exc


# -- arguments of each operation ---------------------------------------------------------------


class _Quality(BaseModel):
    min_cell: int = Field(ge=1)
    identifiers: list[str] = []  # columns that take no part in the count of repeated rows
    min_filled_share: float = Field(DEFAULT_MIN_FILLED_SHARE, gt=0, le=1)  # of a row, to be a copy


class _Keys(BaseModel):
    columns: list[str]


class _Missingness(BaseModel):
    numeric: list[str] = []  # columns the profile reads as numbers
    min_cell: int = Field(ge=1)
    identifiers: list[str] = []
    missing_codes: dict[str, list[str]] = {}  # declared missing codes per column
    max_columns: int = Field(200, ge=2)  # numeric columns compared for near-copies and scales
    outlier_distance: float = Field(10.0, gt=0)  # robust spreads from the median
    skew_max: float = Field(0.5, gt=0, le=1)  # quartile skewness that counts as lopsided
    ordinal_max_levels: int = Field(11, ge=2)  # whole-number columns up to this many levels: coded
    threads: int = Field(1, ge=1)  # oddities read side by side; the answer does not depend on it
    mixed_unit_ratio: float = Field(100.0, gt=1)  # spread of the medians of an amount by currency


class _Checks(BaseModel):
    checks: list[dict[str, Any]]
    rows: Rows | None = None  # when set, only the rows of these parts are checked


class _CrossRules(BaseModel):
    anchors: list[str]  # the columns of the question: a rule must touch one
    mask_only: list[str] = []  # columns read only through their empty cells (the outcome)
    dates: list[str] = []
    numeric: list[str] = []
    categorical: list[str] = []
    years: list[str] = []  # numbers of years that an age band can bound
    unit_groups: dict[str, list[str]] = {}  # unit -> numeric columns of that unit
    min_cell: int = Field(ge=1)
    min_rows: int = Field(30, ge=1)  # fewest rows a rule is read on
    violation_max: float = Field(0.15, gt=0, lt=0.5)
    gate_violation_max: float = Field(0.02, gt=0, lt=0.5)
    conditional_violation_max: float = Field(0.02, gt=0, lt=0.5)
    conditional_outside_max: float = Field(0.5, gt=0, le=1)
    sum_tolerance: float = Field(0.01, ge=0, lt=1)
    start_age: int = Field(14, ge=0)
    max_per_family: int = Field(10, ge=1)
    ordinal_max_levels: int = Field(11, ge=2)
    order_min_rank_r: float = Field(0.3, ge=0, le=1)


class _Order(BaseModel):
    groups: dict[str, list[str]]  # unit -> numeric columns of that unit
    min_cell: int = Field(ge=1)
    violation_max: float
    ordinal_max_levels: int = Field(ge=2)


class _Recipe(BaseModel):
    steps: list[dict[str, Any]]
    checks: list[dict[str, Any]] = []


class _SplitBy(BaseModel):
    seed_sha256: str
    fractions: dict[str, float]
    unit_column: str | None = None  # the split draws once per unit of this column; absent: per row
    outcomes: list[str] = []  # their values take no part in telling which rows are copies
    copy_rule: str | None = None  # the rule that drew the split; absent: the legacy rule


class _Within(BaseModel):
    levels: list[str]
    delimiter: str | None = None  # the cells hold several answers joined by this


class _Complete(BaseModel):
    groups: list[list[str]]
    split: _SplitBy | None = None  # also count the rows of each part of a split by unit
    per_level: list[str] = []  # also count the rows of each level of these columns
    two_level: list[str] = []  # the same for these columns, only if they hold two levels
    distinct: list[str] = []  # also count the levels of these columns
    statistics: list[str] = []  # also the statistics of the numbers of these columns
    level_rows: dict[str, list[str]] = {}  # also the rows of these levels, named as given here
    within: dict[str, _Within] = {}  # also the rows holding one of these levels, per column
    min_cell: int = Field(1, ge=1)  # a level of fewer rows answers None
    missing_codes: dict[str, list[str]] = {}  # the codes a file declares as no answer, per column


class _Leakage(BaseModel):
    outcome: str
    threshold: float
    columns: list[str] | None = None  # the columns to screen; none screens every other column
    rows: Rows | None = None  # when set, only the rows of these parts are read


class _Impute(BaseModel):
    outcome: str
    exposure: str
    covariates: list[str] = []
    reference_level: str | None = None  # the level a two-level categorical exposure is against
    seed: int
    imputations: int = Field(ge=2)
    deltas: list[float]  # shifts of the imputed outcome, in standard deviations of the outcome
    sesoi: float | None = Field(None, gt=0)
    min_cell: int = Field(ge=1)
    # the shift follows the exposure: the arm that is not the reference, or per sd of a number
    by_exposure: bool = True


class _ExposureScan(BaseModel):
    outcomes: list[str]
    exposures: list[str]  # numeric columns, or columns of labels tested by their levels
    adjust: dict[str, list[str]] = {}  # the covariates of each outcome; the same for every exposure
    cluster: str | None = None  # standard errors are clustered by the units of this column
    min_rows: int = Field(ge=3)  # complete rows a test needs
    min_cell: int = Field(ge=1)  # rows an arm of a two-valued exposure or a level of labels needs
    max_levels: int = Field(10, ge=2)  # an exposure of labels with more levels is skipped


class _ExplorationScan(_ExposureScan):
    rows: Rows  # required: a table job scans only the exploration part


class _TableOne(BaseModel):
    exposure: str  # numeric with more than two values: tertiles; otherwise one group per value
    covariates: list[str]  # the columns described in each group; an outcome only once unsealed
    min_cell: int = Field(ge=1)  # a group or a level of fewer rows is left out


class _Overlap(BaseModel):
    column: str
    levels: list[str]  # the other table's levels, already normalised
    numeric: bool  # whether the other table's column holds numbers
    value_map: dict[str, str] = {}


# -- the operations ----------------------------------------------------------------------------


def _quality(frame: pd.DataFrame, args: dict[str, Any]) -> Answer:
    """The quality profile, and the words of ``MISSING_TOKENS`` that at least ``min_cell`` rows of
    a text column hold and that ``as_missing`` made missing: a word can be an answer (a sleep
    disorder named "None"), which ``may_be_answer`` tells. A number column with such cells is not
    reported."""
    a = _Quality.model_validate(args)
    doubts = frame.attrs.get(TOKEN_DOUBT_ATTR, {})
    words = [
        {
            "column": column,
            "kind": TOKEN_ANOMALY,
            "levels": [word],
            "counts": {"n_rows": n},
            "may_be_answer": word in doubts.get(column, ()),
        }
        for column, found in frame.attrs.get(TOKEN_ATTR, {}).items()
        for word, n in found.items()
        if n >= a.min_cell
    ]
    quality = profile_quality(frame, a.min_cell, a.identifiers, a.min_filled_share)
    return {"quality": quality, "token_words": words}


def _keys(frame: pd.DataFrame, args: dict[str, Any]) -> Answer:
    wanted = _Keys.model_validate(args).columns
    return {"keys": {c: key_report(frame, c) for c in wanted if c in frame.columns}}


def _hash(frame: pd.DataFrame, args: dict[str, Any]) -> Answer:
    return {"hash": frame_hash(frame), "rows": len(frame)}


def _missingness(frame: pd.DataFrame, args: dict[str, Any]) -> Answer:
    """The numeric oddities of the typed table: suspect codes, near-copies, columns recorded in
    another unit in some groups, unit breaks and extreme values."""
    a = _Missingness.model_validate(args)
    typed = frame.copy()
    for column in a.numeric:
        if column in typed.columns:
            typed[column] = pd.to_numeric(typed[column], errors="coerce")
    reads: dict[str, Callable[[], Any]] = {
        "suspect_codes": lambda: suspect_codes(typed, a.numeric, a.missing_codes, a.min_cell),
        "near_copies": lambda: near_copies(typed, a.numeric, a.identifiers, a.max_columns),
        "scale_shifts": lambda: scale_shifts(typed, a.numeric, a.max_columns),
        "unit_breaks": lambda: unit_breaks(
            typed, a.numeric, a.identifiers, a.missing_codes, a.max_columns
        ),
        "mixed_units": lambda: mixed_units(typed, a.numeric, a.mixed_unit_ratio, a.max_columns),
        "extremes": lambda: extreme_values(
            typed,
            a.numeric,
            a.missing_codes,
            a.outlier_distance,
            a.skew_max,
            a.min_cell,
            a.max_columns,
            a.ordinal_max_levels,
        ),
    }
    # they only read the table: with threads they run side by side, and the answer is the same
    with ThreadPoolExecutor(max_workers=max(1, min(a.threads, len(reads)))) as pool:
        running = {name: pool.submit(read) for name, read in reads.items()}
        return {name: future.result() for name, future in running.items()}


def _text_variants(frame: pd.DataFrame, args: dict[str, Any]) -> Answer:
    return {"variants": text_variants(frame)}


def _checks(frame: pd.DataFrame, args: dict[str, Any]) -> Answer:
    a = _Checks.model_validate(args)
    try:
        frame = _part_rows(frame, a.rows)
    except ValueError:  # the split is by a unit column the table lacks
        return {"error": UNKNOWN_COLUMN}
    runs: dict[str, Any] = {}
    for raw in a.checks:
        check = DataCheck.model_validate(raw)
        if all(c in frame.columns for c in check.columns):
            runs[check.id] = run_check(frame, check).model_dump(mode="json")
    return {"runs": runs}


def _order(frame: pd.DataFrame, args: dict[str, Any]) -> Answer:
    a = _Order.model_validate(args)
    found = order_candidates(frame, a.groups, a.min_cell, a.violation_max, a.ordinal_max_levels)
    return {"candidates": found}


def _cross_rules(frame: pd.DataFrame, args: dict[str, Any]) -> Answer:
    a = _CrossRules.model_validate(args)
    return {"candidates": cross_rule_candidates(frame, **a.model_dump())}


def _recipe(frame: pd.DataFrame, args: dict[str, Any]) -> Answer:
    """The hash of the table cleaned by ``steps``, computed twice: a replay must give the same."""
    a = _Recipe.model_validate(args)
    recipe = TableRecipe(steps=a.steps, checks=a.checks)
    try:
        out = cleaned(frame, recipe)
        first = frame_hash(out)
        replayed = frame_hash(cleaned(frame, recipe))
    except RecipeError as exc:
        return {"error": f"a step cannot be applied ({exc})"}
    return {"hash": first, "replayed_hash": replayed, "rows": len(out)}


def _value_order(value: Any) -> tuple[bool, float, str]:
    """Sorts numbers by size, also a number the file holds as text, and any other value after them
    by its text."""
    number = pd.to_numeric(str(value), errors="coerce")
    return (bool(pd.isna(number)), 0.0 if pd.isna(number) else float(number), str(value))


def _level_cells(cells: pd.Series) -> pd.Series:
    """The filled cells as the profile reads their levels: text without its edge whitespace, and
    numbers a file holds as text as those numbers, so ``1`` and ``1.0`` are one level."""
    filled = cells.dropna()
    if pd.api.types.is_numeric_dtype(filled):
        return filled
    text = filled.astype("string").str.strip()
    numbers = pd.to_numeric(text, errors="coerce")
    return numbers if len(numbers) and numbers.notna().all() else text


def _rows_per_level(cells: pd.Series, min_cell: int) -> list[int | None]:
    """The rows of each level of ``cells`` in the order of the values; a level of fewer than
    ``min_cell`` rows is None, so no small count leaves. When the rows left without a count are
    fewer than ``min_cell``, the smallest count goes too, so none of them is the filled rows less
    the counts shown."""
    counts = sorted(_level_cells(cells).value_counts().items(), key=lambda kv: _value_order(kv[0]))
    shown: list[int | None] = [int(n) if n >= min_cell else None for _, n in counts]
    hidden = sum(int(n) for _, n in counts if n < min_cell)
    while 0 < hidden < min_cell and any(n is not None for n in shown):
        smallest = min((i for i, n in enumerate(shown) if n is not None), key=lambda i: shown[i])
        hidden += shown[smallest]
        shown[smallest] = None
    return shown


def _statistics(cells: pd.Series, min_cell: int) -> Answer | None:
    """The statistics a card shows of the numbers of ``cells``, each a size and a sign (see
    ``_signed``), with the tails a disclosure level shows in place of the extremes; None with too
    few numbers for statistics to leave the profile."""
    numbers = pd.to_numeric(_level_cells(cells), errors="coerce").dropna().astype("float64")
    numbers = numbers[np.isfinite(numbers)]
    if len(numbers) < summary_floor(min_cell):
        return None
    low, high = number_tails(numbers)
    found = {**number_statistics(numbers), "p1": low, "p99": high}
    return {name: None if x is None else _signed(x) for name, x in found.items()}


def _cells_and_keys(cells: pd.Series, listed: list[str]) -> tuple[pd.Series, dict[str, Any]]:
    """The filled cells and, for each level of ``listed`` as a card spells it, the value that
    stands for it among them: a date cast by the recipe no longer reads as the file spelled it,
    and a true or false cell is no number."""
    filled = cells.dropna()
    if pd.api.types.is_datetime64_any_dtype(filled):
        return filled, {v: pd.to_datetime(v, errors="coerce") for v in listed}
    if pd.api.types.is_bool_dtype(filled):
        return filled.astype("string"), {v: v.strip() for v in listed}
    held = _level_cells(cells)
    numeric = pd.api.types.is_numeric_dtype(held)
    return held, {v: pd.to_numeric(v, errors="coerce") if numeric else v.strip() for v in listed}


def _rows_of_levels(cells: pd.Series, listed: list[str], min_cell: int) -> Answer:
    """The rows of each level of ``listed`` and how many other levels the cells hold. A count
    below ``min_cell`` is None, zero included, so the answer never tells whether a listed value
    (an identifier, say) is in the table; when the rows left
    without a count are fewer than ``min_cell``, the smallest count goes too, so none of them is
    the filled rows less the counts shown."""
    held, keys = _cells_and_keys(cells, listed)
    counts = held.value_counts()
    rows = {v: int(counts.get(key, 0)) for v, key in keys.items()}
    others = counts[~counts.index.isin(list(keys.values()))]
    shown = {v: n for v, n in rows.items() if n >= min_cell}
    hidden = int(others.sum()) + sum(n for n in rows.values() if 0 < n < min_cell)
    while 0 < hidden < min_cell and shown:
        smallest = min(shown, key=lambda v: shown[v])
        hidden += shown.pop(smallest)
    return {
        "counts": {v: shown.get(v) for v in rows},
        "unlisted": len(others),
    }


def _holds_levels(cells: pd.Series, within: _Within) -> pd.Series:
    """Which rows hold one of the levels: a filled cell that is one of them, or, with a delimiter,
    one that names it among its answers."""
    if within.delimiter:
        wanted = {level.strip() for level in within.levels}
        answers = cells.dropna().astype("string").str.split(within.delimiter, regex=False)
        found = answers.map(lambda parts: any(part.strip() in wanted for part in parts))
    else:
        held, keys = _cells_and_keys(cells, within.levels)
        found = held.isin(list(keys.values()))
    return found.astype(bool).reindex(cells.index, fill_value=False)


def _rows_within(cells: pd.DataFrame, a: _Complete) -> Answer:
    """For each column of ``within``, the rows that hold one of its levels and how many of those
    are complete on the first group. Whether a cell of that group is filled is all that is read of
    it. A count that names fewer than ``min_cell`` rows, by itself or by what it leaves out of the
    table or of the rows complete on the group, answers None."""
    named = [c for c in (a.groups[0] if a.groups else []) if c in cells.columns]
    complete = cells[named].notna().all(axis=1)
    found: Answer = {}
    for column, within in a.within.items():
        if column not in cells:
            continue
        holds = _holds_levels(cells[column], within)
        rows, kept = int(holds.sum()), int((holds & complete).sum())
        few_rows = names_small(rows, len(cells), a.min_cell)
        few_kept = names_small(kept, rows, a.min_cell) or names_small(
            kept, int(complete.sum()), a.min_cell
        )
        found[column] = {
            "rows": None if few_rows else rows,
            "complete": None if few_rows or few_kept else kept,
        }
    return found


def _without_declared_codes(frame: pd.DataFrame, codes: dict[str, list[str]]) -> pd.DataFrame:
    """``frame`` with the cells that hold a code the file declares as no answer empty: a code is
    neither a filled cell nor a level."""
    out = frame.copy(deep=False)
    for column, listed in codes.items():
        if column in out.columns and listed:
            out[column] = out[column].mask(coded_cells(out[column], listed))
    return out


def _complete(frame: pd.DataFrame, args: dict[str, Any]) -> Answer:
    """Rows complete on each set of columns; a column the table lacks is left out of its set and a
    cell that holds a code of ``missing_codes`` is empty.
    With ``per_level`` the answer also holds the rows of each level of those columns, of each
    column of ``two_level`` only when it holds two levels; with ``distinct``, the levels and the
    filled cells of those columns; with ``statistics`` and ``level_rows``, what a card shows of
    those columns; with ``within``, the rows that hold given levels (see ``_rows_within``). With
    ``split``
    it also holds the rows of each part of the split, the digest of its part labels and how many
    units and sets of copies (``overlap``) have rows in more than one part; the split keeps each
    unit and each set of copies whole, so both are 0, and the codes take no part in it."""
    a = _Complete.model_validate(args)
    cells = _without_declared_codes(frame, a.missing_codes)
    counts = [
        int(cells[[c for c in group if c in cells.columns]].notna().all(axis=1).sum())
        for group in a.groups
    ]
    answer: Answer = {"rows": len(frame), "complete": counts}
    if a.per_level or a.two_level:
        held = [c for c in a.two_level if c in cells and _level_cells(cells[c]).nunique() == 2]
        answer["per_level"] = {
            c: _rows_per_level(cells[c], a.min_cell) for c in [*a.per_level, *held] if c in cells
        }
    if a.distinct:
        levels = {c: _level_cells(cells[c]) for c in a.distinct if c in cells}
        answer["distinct"] = {c: int(held.nunique()) for c, held in levels.items()}
        answer["filled"] = {c: int(held.notna().sum()) for c, held in levels.items()}
    if a.statistics:
        answer["statistics"] = {
            c: _statistics(cells[c], a.min_cell) for c in a.statistics if c in cells
        }
    if a.level_rows:
        answer["level_rows"] = {
            c: _rows_of_levels(cells[c], listed, a.min_cell)
            for c, listed in a.level_rows.items()
            if c in cells
        }
    if a.within:
        answer["within"] = _rows_within(cells, a)
    if a.split is not None:
        unit = a.split.unit_column
        if unit is not None and unit not in frame.columns:
            return {"error": UNKNOWN_COLUMN}
        units = None if unit is None else frame[unit]
        outcomes = a.split.outcomes
        rule = a.split.copy_rule or LEGACY_COPY_RULE
        labels = split_labels(
            len(frame),
            a.split.seed_sha256,
            a.split.fractions,
            units,
            frame,
            outcomes,
            rule,
        )
        answer["parts"] = {
            name: int((labels == code).sum())
            for code, name in PART_NAMES.items()
            if name in a.split.fractions
        }
        answer["mask_digest"] = mask_digest(labels)
        answer["overlap"] = parts_shared(labels, units, frame, outcomes, rule)
    return answer


def _leakage(frame: pd.DataFrame, args: dict[str, Any]) -> Answer:
    a = _Leakage.model_validate(args)
    try:
        frame = _part_rows(frame, a.rows)
    except ValueError:  # the split is by a unit column the table lacks
        return {"error": UNKNOWN_COLUMN}
    wanted = a.columns if a.columns is not None else [str(c) for c in frame.columns]
    others = [c for c in wanted if c != a.outcome and c in frame.columns]
    return {"flags": leakage_screen(frame, a.outcome, others, a.threshold)[0]}


def _signed(x: float) -> Answer:
    """A number that may be negative as a size and a sign: an answer holds no negative number."""
    return {"abs": abs(x), "negative": x < 0}


def impute_sensitivity(frame: pd.DataFrame, args: dict[str, Any]) -> Answer:
    """The operation ``impute_sensitivity``. It is not in ``OPS`` yet: a runner can call only the
    operations named by ``TableOp`` in the contract, which does not list this one, so the engine
    calls it here for a table it holds.

    The pooled coefficient of ``exposure`` on ``outcome`` (least squares, HC3) over
    ``imputations`` tables completed under missing at random, and under each shift of the imputed
    outcome. Every size of an estimate is a size with a sign (``_signed``); a table that cannot be
    served answers ``status`` ``fail`` with a fixed ``reason``."""
    a = _Impute.model_validate(args)
    try:
        found = sensitivity(
            frame,
            outcome=a.outcome,
            exposure=a.exposure,
            covariates=a.covariates,
            reference_level=a.reference_level,
            seed=a.seed,
            imputations=a.imputations,
            deltas=a.deltas,
            sesoi=a.sesoi,
            min_rows=a.min_cell,
            by_exposure=a.by_exposure,
        )
    except ImputationError as error:
        return {"imputed": {"status": "fail", "reason": error.reason}}

    def row(shift: float | None, pooled) -> Answer:
        low, high = pooled.interval()
        return {
            **({} if shift is None else {"delta": _signed(shift)}),
            "estimate": _signed(pooled.value),
            "ci_low": _signed(low),
            "ci_high": _signed(high),
            "p_value": pooled.p_value,
            "df": pooled.df,
            "fmi": pooled.fmi,
        }

    return {
        "imputed": {
            "status": "pass",
            "imputations": a.imputations,
            "rows": found["rows"],
            "outcome_sd": found["outcome_sd"],
            "complete_case": row(None, found["complete_case"]),
            "grid": [row(shift, pooled) for shift, pooled in found["grid"].items()],
            "reaches": found["reaches"],
            "tipping": None if found["tipping"] is None else _signed(found["tipping"]),
        }
    }


def exposure_scan(frame: pd.DataFrame, args: dict[str, Any]) -> Answer:
    """The scan over a frame a stage already holds; ``exploration_scan`` is the one a table job
    can ask for.

    Each outcome fitted on each exposure with the covariates of that outcome (least squares,
    robust standard errors, see ``association``). An answer holds, for each test, the exposure
    and outcome names, the estimate as a size and a sign (``_signed``), its standard error, the
    two-sided p, the rows used and the size of the effect in standard deviations; and the number
    of tests skipped. A test of an exposure of labels has no estimate and no standard error (both
    None), but its number of levels and its Wald F. No row and no cell value of one row leaves."""
    a = _ExposureScan.model_validate(args)
    tests, skipped = association_scan(
        frame,
        outcomes=a.outcomes,
        exposures=a.exposures,
        adjust=a.adjust,
        cluster=a.cluster,
        min_rows=a.min_rows,
        min_cell=a.min_cell,
        max_levels=a.max_levels,
    )
    return {
        "exposure_scan": {
            "tests": [
                {
                    "exposure": t.exposure,
                    "outcome": t.outcome,
                    "estimate": None if t.estimate is None else _signed(t.estimate),
                    "se": t.se,
                    "p_value": t.p_value,
                    "n": t.n,
                    "effect": t.effect,
                    **(
                        {"levels": t.levels, "statistic": t.statistic}
                        if t.levels is not None
                        else {}
                    ),
                }
                for t in tests
            ],
            "skipped": skipped,
        }
    }


def exploration_scan(frame: pd.DataFrame, args: dict[str, Any]) -> Answer:
    """The operation ``exposure_scan`` of a table job: the scan of ``exposure_scan`` over the
    exploration rows of the split and no other. Any other ``rows`` answer a fixed reason, whatever
    the state of the run, so no table job scans a confirmation or a reserve row. The answer also
    states the rows of the part (``n_rows``)."""
    a = _ExplorationScan.model_validate(args)
    if a.rows.parts != [EXPLORATION]:
        return {"exposure_scan": {"reason": EXPLORATION_ONLY}}
    named = {
        *a.outcomes,
        *a.exposures,
        *(c for columns in a.adjust.values() for c in columns),
        *([a.cluster] if a.cluster else []),
        *([a.rows.unit_column] if a.rows.unit_column else []),
    }
    if not named <= {str(c) for c in frame.columns}:
        return {"error": UNKNOWN_COLUMN}
    part = _part_rows(frame, a.rows)
    found = exposure_scan(_as_numbers(part, a), args)
    return {"exposure_scan": {**found["exposure_scan"], "n_rows": len(part)}}


def _as_numbers(part: pd.DataFrame, a: _ExplorationScan) -> pd.DataFrame:
    """The rows with the outcomes and exposures read as numbers, since a file gives its cells as
    text and a scan fits numbers. A cell that is no number is missing. An exposure with no number
    in any filled cell stays as its labels, which the scan tests by their levels. A covariate is
    read as numbers only when every filled cell of it is one; otherwise its levels are
    indicators."""
    columns = {c: _numbers(part[c], []) for c in a.outcomes}
    for exposure in a.exposures:
        numbers = _numbers(part[exposure], [])
        if numbers.notna().any() or part[exposure].notna().sum() == 0:
            columns[exposure] = numbers
    for covariate in {c for names in a.adjust.values() for c in names}:
        numbers = _numbers(part[covariate], [])
        if numbers.notna().sum() == part[covariate].notna().sum():
            columns[covariate] = numbers
    return part.assign(**columns)


_TERTILES = {2: ("low", "high"), 3: ("low", "middle", "high")}


def _groups(exposure: pd.Series) -> tuple[pd.Series, dict[str, tuple[float, float]]]:
    """The group of each row, and the cut points of each tertile group as (above, up to). The
    group is the tertile of a numeric exposure with more than two values (fewer groups when ties
    leave fewer cut points), otherwise the exposure's own value as text, which has no cut points.
    The first group has no lower cut point and the last no upper one: they are -inf and +inf."""
    if pd.api.types.is_numeric_dtype(exposure) and exposure.nunique() > 2:
        codes, edges = pd.qcut(exposure, 3, labels=False, duplicates="drop", retbins=True)
        words = _TERTILES.get(int(codes.max()) + 1 if codes.notna().any() else 0)
        if not words:
            return pd.Series(None, index=exposure.index), {}
        edges = [-np.inf, *edges[1:-1], np.inf]
        cuts = {w: (edges[i], edges[i + 1]) for i, w in enumerate(words)}
        return codes.map(dict(enumerate(words))), cuts
    return exposure.astype(str).where(exposure.notna()), {}


def table_one(frame: pd.DataFrame, args: Answer) -> Answer:
    """The operation ``table_one``. It is not in ``OPS``: it runs on a frame the engine holds.

    The columns described by exposure group: the rows of each group, and for each listed column
    the mean (a size and a sign, see ``_signed``) and the standard deviation of a numeric one, or
    the rows and share of each level of a categorical one. The groups come in the order of the
    exposure (low, middle, high for a numeric exposure) with the cut points that bound each (the
    ``above`` and ``up_to`` of a tertile, left out at an open end). A group of fewer than
    ``min_cell`` rows and a level of fewer than ``min_cell`` rows in a group are left out;
    ``suppressed`` counts the groups left out. No row and no cell value of one row leaves. Which
    columns may be listed is the caller's decision: an outcome of a sealed analysis is listed only
    after the unseal."""
    a = _TableOne.model_validate(args)
    group, cuts = _groups(frame[a.exposure])
    order = [w for w in _TERTILES[3] if w in cuts] or sorted(group.dropna().unique())
    edges = {name: _bin_edges(frame[name]) for name in a.covariates if name in frame}
    out: list[Answer] = []
    suppressed = 0
    for label in order:
        part = frame.loc[group == label]
        if len(part) < a.min_cell:
            suppressed += 1
            continue
        columns = [
            _summary(name, part[name].dropna(), a.min_cell, edges.get(name))
            for name in a.covariates
        ]
        cut = {}
        if label in cuts:
            above, up_to = cuts[label]
            cut = {
                "above": _signed(float(above)) if np.isfinite(above) else None,
                "up_to": _signed(float(up_to)) if np.isfinite(up_to) else None,
            }
        out.append({"label": str(label), "n": len(part), **cut, "columns": columns})
    return {
        "table_one": {
            "exposure": a.exposure,
            "groups": out,
            "suppressed": suppressed,
        }
    }


def _summary(name: str, cells: pd.Series, min_cell: int, edges: np.ndarray | None = None) -> Answer:
    """One column over the non-missing ``cells`` of one group: the count, and the mean (a size and
    a sign, see ``_signed``) and standard deviation of a numeric column, or the share of each
    level of at least ``min_cell`` rows of a categorical one. A numeric column of at least
    ``summary_floor(min_cell)`` rows, the floor that every other statistics answer keeps, also
    gives its 5th, 25th, 50th, 75th and 95th percentile as ``quantiles``; a smaller group gives
    none, since its quartiles are one or two rows each. A level gives the Wilson 95% interval of
    its share."""
    if pd.api.types.is_numeric_dtype(cells):
        found: Answer = {
            "column": name,
            "kind": "numeric",
            "n": len(cells),
            "mean": _signed(float(cells.mean())) if len(cells) else None,
            "sd": float(cells.std(ddof=1)) if len(cells) > 1 else None,
        }
        if len(cells) >= summary_floor(min_cell):
            cuts = np.percentile(cells.to_numpy(dtype="float64"), _QUANTILE_POINTS)
            found["quantiles"] = {
                word: _signed(float(cut)) for word, cut in zip(_QUANTILE_WORDS, cuts, strict=True)
            }
            if edges is not None:
                found["bins"] = {
                    "edges": [_signed(float(e)) for e in edges],
                    "counts": _bin_counts(cells, edges, min_cell),
                }
        return found
    counts = cells.astype(str).value_counts()
    return {
        "column": name,
        "kind": "categorical",
        "n": len(cells),
        "levels": [
            {
                "label": str(level),
                "count": int(n),
                "share": int(n) / len(cells),
                **dict(zip(("ci_low", "ci_high"), _wilson(int(n), len(cells)), strict=True)),
            }
            for level, n in sorted(counts.items())
            if n >= min_cell
        ],
    }


_BINS = 10


def _bin_edges(column: pd.Series) -> np.ndarray | None:
    """The edges of ``_BINS`` equal bins between the 1st and 99th percentile of a numeric column
    over all its rows (the tails that stand in for the extremes, ``number_tails``), shared by
    every group so the groups' histograms compare; the first and last bin are open. None for a
    column that is not numeric, has too few numbers for statistics or does not vary."""
    if not pd.api.types.is_numeric_dtype(column):
        return None
    numbers = column.dropna().astype("float64")
    numbers = numbers[np.isfinite(numbers)]
    if len(numbers) < 2 or numbers.nunique() < 2:
        return None
    low, high = number_tails(numbers)
    return np.linspace(low, high, _BINS + 1) if high > low else None


def _bin_counts(cells: pd.Series, edges: np.ndarray, min_cell: int) -> list[int | None]:
    """The rows of ``cells`` in each bin of ``edges``; a bin of fewer than ``min_cell`` rows, empty
    ones included, is None, and the smallest shown count goes too when the rows left without a
    count are fewer than ``min_cell`` (``_rows_per_level``, the rule of every other count)."""
    index = np.digitize(cells.to_numpy(dtype="float64"), edges[1:-1])
    shown = _rows_per_level(pd.Series(index), min_cell)
    present = sorted(set(index.tolist()))
    counts: list[int | None] = [None] * _BINS
    for bin_, count in zip(present, shown, strict=True):
        counts[bin_] = count
    return counts


_QUANTILE_WORDS = ("p5", "p25", "median", "p75", "p95")
_QUANTILE_POINTS = (5, 25, 50, 75, 95)
_Z95 = 1.959963984540054


def _wilson(count: int, n: int) -> tuple[float, float]:
    """The Wilson score interval, 95%, of ``count`` of ``n``."""
    p = count / n
    centre = (p + _Z95**2 / (2 * n)) / (1 + _Z95**2 / n)
    half = _Z95 * np.sqrt(p * (1 - p) / n + _Z95**2 / (4 * n**2)) / (1 + _Z95**2 / n)
    return float(max(centre - half, 0.0)), float(min(centre + half, 1.0))


def _estimate(frame: pd.DataFrame, args: dict[str, Any]) -> Answer:
    """The operation ``estimate``: a registry program on the exploration rows. The registry lives
    in ``logos_analysis``, which imports this package, so the call is made when it is asked for."""
    from logos_analysis.estimate_op import estimate_exploration

    return estimate_exploration(frame, args)


def _leverage(frame: pd.DataFrame, args: dict[str, Any]) -> Answer:
    """The operation ``leverage``: hat values of a program's design, outcome-blind."""
    from logos_analysis.diagnose_op import leverage

    return leverage(frame, args)


def _residuals(frame: pd.DataFrame, args: dict[str, Any]) -> Answer:
    """The operation ``residuals``: studentized residuals of a program, exploration rows only."""
    from logos_analysis.diagnose_op import residuals

    return residuals(frame, args)


def _influence(frame: pd.DataFrame, args: dict[str, Any]) -> Answer:
    """The operation ``influence``: Cook's distances and the estimate without the most influential
    rows, exploration rows only."""
    from logos_analysis.diagnose_op import influence

    return influence(frame, args)


def _spread(frame: pd.DataFrame, args: dict[str, Any]) -> Answer:
    """The operation ``spread``: Breusch-Pagan and the spread of residuals by group, exploration
    rows only."""
    from logos_analysis.diagnose_op import spread

    return spread(frame, args)


def _form(frame: pd.DataFrame, args: dict[str, Any]) -> Answer:
    """The operation ``form``: RESET and the mean residual by bin of the exposure, exploration rows
    only."""
    from logos_analysis.diagnose_op import form

    return form(frame, args)


def _overlap(frame: pd.DataFrame, args: dict[str, Any]) -> Answer:
    a = _Overlap.model_validate(args)
    series = frame[a.column]
    if a.numeric and is_numeric(series):
        return {"overlap": range_overlap(series, a.levels)}
    return {"overlap": overlap_share(level_set(series, a.value_map), set(a.levels))}


OPS: dict[str, Callable[[pd.DataFrame, dict[str, Any]], Answer]] = {
    "quality": _quality,
    "keys": _keys,
    "hash": _hash,
    "missingness": _missingness,
    "text_variants": _text_variants,
    "checks": _checks,
    "order_candidates": _order,
    "recipe": _recipe,
    "complete": _complete,
    "leakage": _leakage,
    "overlap": _overlap,
    "relations": relations,
    "covariate_screen": covariate_screen,
    "collinearity": collinearity,
    "unit_icc": unit_icc,
    "dominance": dominance,
    "screening": screening,
    "cross_rules": _cross_rules,
    "exposure_scan": exploration_scan,
    "lead_scan": lead_scan,
    "marginals": marginals,
    "balance": balance,
    "positivity": positivity,
    "sparsity": sparsity,
    "missing_by": missing_by,
    "reliability": reliability,
    "estimate": _estimate,
    "partial_association": partial_association,
    "leverage": _leverage,
    "residuals": _residuals,
    "influence": _influence,
    "spread": _spread,
    "form": _form,
}

#: Whether each operation is outcome-blind: given the outcomes of a sealed analysis in its
#: ``outcomes`` argument, it reads an outcome only alone or through its empty cells, never with
#: another column, so its answer stays the same when the present values of an outcome are shuffled
#: among its rows. While the results are sealed only these answer on the confirmation rows
#: (``logos_tables.firewall``). The others read whole rows (a hash, a repeated row), several
#: columns that may hold an outcome (a relation, a rule between columns) or the outcome by unit.
OUTCOME_BLIND: dict[str, bool] = {
    **dict.fromkeys(OPS, False),
    **dict.fromkeys(
        (
            "marginals",
            "balance",
            "positivity",
            "sparsity",
            "missing_by",
            "reliability",
            "collinearity",
            "leverage",
        ),
        True,
    ),
    # reads an outcome with other columns, on the exploration rows alone
    "partial_association": False,
}


def answer_calls(
    frame: pd.DataFrame, calls: list[TableCall], recipe: TableRecipe | None = None
) -> list[Answer]:
    """One answer per call, over ``frame`` (missing cells already missing) cleaned by ``recipe``
    when there is one. A recipe that cannot apply answers every call with its error."""
    if recipe is not None:
        try:
            frame = cleaned(frame, recipe)
        except RecipeError as exc:
            return [{"error": f"the recipe cannot be applied ({exc})"} for _ in calls]
    return [_answer_one(frame, call) for call in calls]


def _answer_one(frame: pd.DataFrame, call: TableCall) -> Answer:
    # an operation that names a split by a unit the table lacks answers with the column error,
    # as the others do, instead of failing every call of the job
    try:
        return OPS[call.op](frame, call.args)
    except MissingUnit:
        return {"error": UNKNOWN_COLUMN}


def answer(raw: pd.DataFrame, ask: TableAsk) -> list[Answer]:
    """The answers to ``ask`` over a table as read from its file (cells as the file gave them)."""
    kept = kept_words(ask.recipe.steps) if ask.recipe is not None else None
    return answer_calls(as_missing(stored(raw), kept), ask.calls, ask.recipe)
