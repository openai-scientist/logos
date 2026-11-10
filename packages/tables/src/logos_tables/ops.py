"""The computations over one table that a stage asks for, run where the table is: in the
engine for a file on the Platform, on the researcher's runner for a file that stays on their
machine. Both run this module, so a table gives the same answers wherever it lives.

Each operation takes the table (empty cells and missing tokens already missing, the cleaning
recipe already applied when the ask carries one) and its arguments, and returns aggregates only:
counts, shares, hashes, column names and level labels. No row and no cell value of a single row
leaves an operation."""

from __future__ import annotations

from collections.abc import Callable
from io import BytesIO
from typing import Any

import pandas as pd
from logos_contract.jobs import TableAsk, TableCall, TableRecipe
from pydantic import BaseModel, Field

from logos_tables.association import association_scan
from logos_tables.blind import leakage_flags
from logos_tables.checks import DataCheck, order_candidates, run_check
from logos_tables.collinearity import collinearity
from logos_tables.covariate_screen import covariate_screen
from logos_tables.dominance import dominance
from logos_tables.harmonise import is_numeric, level_set, overlap_share, range_overlap
from logos_tables.imputation import ImputationError, sensitivity
from logos_tables.keys import key_report
from logos_tables.masks import TOKEN_ANOMALY, TOKEN_ATTR, as_missing
from logos_tables.numeric_anomalies import (
    extreme_values,
    near_copies,
    scale_shifts,
    suspect_codes,
    unit_breaks,
)
from logos_tables.quality import profile_quality, text_variants
from logos_tables.recipe import RecipeError, RecipeStep, apply_recipe, frame_hash, kept_words
from logos_tables.relations import UNKNOWN_COLUMN, relations
from logos_tables.screening import screening
from logos_tables.split import PART_NAMES, mask_digest, parts_shared, split_labels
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


class _Checks(BaseModel):
    checks: list[dict[str, Any]]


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


class _Complete(BaseModel):
    groups: list[list[str]]
    split: _SplitBy | None = None  # also count the rows of each part of a split by unit


class _Leakage(BaseModel):
    outcome: str
    threshold: float
    columns: list[str] | None = None  # the columns to screen; none screens every other column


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


class _ExposureScan(BaseModel):
    outcomes: list[str]
    exposures: list[str]  # numeric or two-valued (0 and 1) columns
    adjust: dict[str, list[str]] = {}  # the covariates of each outcome; the same for every exposure
    cluster: str | None = None  # standard errors are clustered by the units of this column
    min_rows: int = Field(ge=3)  # complete rows a test needs
    min_cell: int = Field(ge=1)  # rows an arm of a two-valued exposure needs


class _TableOne(BaseModel):
    exposure: str  # numeric with more than two values: tertiles; otherwise one group per value
    covariates: list[str]  # the columns described in each group; never the outcome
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
    disorder named "None"). A number column with such cells is not reported."""
    a = _Quality.model_validate(args)
    words = [
        {"column": column, "kind": TOKEN_ANOMALY, "levels": [word], "counts": {"n_rows": n}}
        for column, found in frame.attrs.get(TOKEN_ATTR, {}).items()
        for word, n in found.items()
        if n >= a.min_cell
    ]
    return {"quality": profile_quality(frame, a.min_cell, a.identifiers), "token_words": words}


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
    return {
        "suspect_codes": suspect_codes(typed, a.numeric, a.missing_codes, a.min_cell),
        "near_copies": near_copies(typed, a.numeric, a.identifiers, a.max_columns),
        "scale_shifts": scale_shifts(typed, a.numeric, a.max_columns),
        "unit_breaks": unit_breaks(typed, a.numeric, a.identifiers, a.missing_codes, a.max_columns),
        "extremes": extreme_values(
            typed,
            a.numeric,
            a.missing_codes,
            a.outlier_distance,
            a.skew_max,
            a.min_cell,
            a.max_columns,
        ),
    }


def _text_variants(frame: pd.DataFrame, args: dict[str, Any]) -> Answer:
    return {"variants": text_variants(frame)}


def _checks(frame: pd.DataFrame, args: dict[str, Any]) -> Answer:
    runs: dict[str, Any] = {}
    for raw in _Checks.model_validate(args).checks:
        check = DataCheck.model_validate(raw)
        if all(c in frame.columns for c in check.columns):
            runs[check.id] = run_check(frame, check).model_dump(mode="json")
    return {"runs": runs}


def _order(frame: pd.DataFrame, args: dict[str, Any]) -> Answer:
    a = _Order.model_validate(args)
    found = order_candidates(frame, a.groups, a.min_cell, a.violation_max, a.ordinal_max_levels)
    return {"candidates": found}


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


def _complete(frame: pd.DataFrame, args: dict[str, Any]) -> Answer:
    """Rows complete on each set of columns; a column the table lacks is left out of its set.
    With ``split`` the answer also holds the rows of each part of the split, the digest of its part
    labels and how many units and sets of copies (``overlap``) have rows in more than one part;
    the split keeps each unit and each set of copies whole, so both are 0."""
    a = _Complete.model_validate(args)
    counts = [
        int(frame[[c for c in group if c in frame.columns]].notna().all(axis=1).sum())
        for group in a.groups
    ]
    answer: Answer = {"rows": len(frame), "complete": counts}
    if a.split is not None:
        unit = a.split.unit_column
        if unit is not None and unit not in frame.columns:
            return {"error": UNKNOWN_COLUMN}
        units = None if unit is None else frame[unit]
        outcomes = a.split.outcomes
        labels = split_labels(
            len(frame), a.split.seed_sha256, a.split.fractions, units, frame, outcomes
        )
        answer["parts"] = {
            name: int((labels == code).sum())
            for code, name in PART_NAMES.items()
            if name in a.split.fractions
        }
        answer["mask_digest"] = mask_digest(labels)
        answer["overlap"] = parts_shared(labels, units, frame, outcomes)
    return answer


def _leakage(frame: pd.DataFrame, args: dict[str, Any]) -> Answer:
    a = _Leakage.model_validate(args)
    wanted = a.columns if a.columns is not None else [str(c) for c in frame.columns]
    others = [c for c in wanted if c != a.outcome and c in frame.columns]
    return {"flags": leakage_flags(frame, a.outcome, others, a.threshold)}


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
    """The operation ``exposure_scan``. It is not in ``OPS`` yet, for the reason given at
    ``impute_sensitivity``.

    Each outcome fitted on each exposure with the covariates of that outcome (least squares,
    robust standard errors, see ``association``). An answer holds, for each test, the exposure
    and outcome names, the estimate as a size and a sign (``_signed``), its standard error, the
    two-sided p, the rows used and the size of the effect in standard deviations; and the number
    of tests skipped. No row and no cell value of one row leaves."""
    a = _ExposureScan.model_validate(args)
    tests, skipped = association_scan(
        frame,
        outcomes=a.outcomes,
        exposures=a.exposures,
        adjust=a.adjust,
        cluster=a.cluster,
        min_rows=a.min_rows,
        min_cell=a.min_cell,
    )
    return {
        "exposure_scan": {
            "tests": [
                {
                    "exposure": t.exposure,
                    "outcome": t.outcome,
                    "estimate": _signed(t.estimate),
                    "se": t.se,
                    "p_value": t.p_value,
                    "n": t.n,
                    "effect": t.effect,
                }
                for t in tests
            ],
            "skipped": skipped,
        }
    }


_TERTILES = {2: ("low", "high"), 3: ("low", "middle", "high")}


def _groups(exposure: pd.Series) -> pd.Series:
    """The group of each row: the tertile of a numeric exposure with more than two values (fewer
    groups when ties leave fewer cut points), otherwise the exposure's own value as text."""
    if pd.api.types.is_numeric_dtype(exposure) and exposure.nunique() > 2:
        codes = pd.qcut(exposure, 3, labels=False, duplicates="drop")
        words = _TERTILES.get(int(codes.max()) + 1 if codes.notna().any() else 0)
        return codes.map(dict(enumerate(words))) if words else pd.Series(None, index=exposure.index)
    return exposure.astype(str).where(exposure.notna())


def table_one(frame: pd.DataFrame, args: Answer) -> Answer:
    """The operation ``table_one``. It is not in ``OPS``: it runs on a frame the engine holds.

    The covariates described by exposure group: the rows of each group, and for each covariate the
    mean (a size and a sign, see ``_signed``) and the standard deviation of a numeric one, or the
    share of each level of a categorical one. A group of fewer than ``min_cell`` rows and a level
    of fewer than ``min_cell`` rows in a group are left out; ``suppressed`` counts the groups left
    out. No row and no cell value of one row leaves."""
    a = _TableOne.model_validate(args)
    group = _groups(frame[a.exposure])
    out: list[Answer] = []
    suppressed = 0
    for label in sorted(group.dropna().unique()):
        part = frame.loc[group == label]
        if len(part) < a.min_cell:
            suppressed += 1
            continue
        columns = [_summary(name, part[name].dropna(), a.min_cell) for name in a.covariates]
        out.append({"label": str(label), "n": len(part), "columns": columns})
    return {
        "table_one": {
            "exposure": a.exposure,
            "groups": out,
            "suppressed": suppressed,
        }
    }


def _summary(name: str, cells: pd.Series, min_cell: int) -> Answer:
    """One column over the non-missing ``cells`` of one group: the count, and the mean (a size and
    a sign, see ``_signed``) and standard deviation of a numeric column, or the share of each
    level of at least ``min_cell`` rows of a categorical one."""
    if pd.api.types.is_numeric_dtype(cells):
        return {
            "column": name,
            "kind": "numeric",
            "n": len(cells),
            "mean": _signed(float(cells.mean())) if len(cells) else None,
            "sd": float(cells.std(ddof=1)) if len(cells) > 1 else None,
        }
    counts = cells.astype(str).value_counts()
    return {
        "column": name,
        "kind": "categorical",
        "n": len(cells),
        "levels": [
            {"label": str(level), "share": int(n) / len(cells)}
            for level, n in sorted(counts.items())
            if n >= min_cell
        ],
    }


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
    return [OPS[call.op](frame, call.args) for call in calls]


def answer(raw: pd.DataFrame, ask: TableAsk) -> list[Answer]:
    """The answers to ``ask`` over a table as read from its file (cells as the file gave them)."""
    kept = kept_words(ask.recipe.steps) if ask.recipe is not None else None
    return answer_calls(as_missing(stored(raw), kept), ask.calls, ask.recipe)
