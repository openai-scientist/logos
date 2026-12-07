"""The cleaning steps of layer 2: the catalogue, how a step is applied, the rule that no step is
chosen by the outcome, and the row-locality test.

A step is applied to the table with the outcome taken out, so it cannot read it; the outcome's
cells follow their rows back. The one exception is a step of class ``outcome``, which changes only
the type or the codes of the outcome itself (``yes``/``no`` to 1/0) and reads nothing else.

Row locality (from the spike): a step that belongs to layer 2 gives each row the same result
whatever rows come with it. The test applies the step to a table and to random halves of it and
compares every shared row by meaning: numbers within a tolerance, text without edge spaces, a
missing cell equal to a missing cell. The result is a signal, not a gate: a step that learns from
other rows (a mean fill, a standardisation, a frequency code) is labelled as learning from the
data, always waits for a person, and tells the design stage it should learn inside the fold. A
step that adds or drops rows is measured by its effect on the rows instead.
The test is a probability: a step that learns but rarely changes a result can pass it (a mean fill
of five gaps in 45 thousand rows, none of them in the sample). So a kind the catalogue knows learns
from the data (``learns``) carries the label without the test; the test is the signal for the
other kinds."""

from __future__ import annotations

import unicodedata
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from logos_data.objects import StepClass

#: Parameter names that name a column the step reads besides its own.
REFERENCE_PARAMS = ("by", "using", "reference", "group", "target")
LOCALITY_TRIALS = 5
LOCALITY_SAMPLE = 4000
RTOL = 1e-9
ATOL = 1e-12


class StepRefused(ValueError):
    """The step cannot be part of layer 2; ``reason`` names the rule."""

    def __init__(self, reason: str, message: str) -> None:
        super().__init__(message)
        self.reason = reason


class OutcomeUsed(StepRefused):
    """The step reads the outcome or was chosen from it."""


# ---- cells --------------------------------------------------------------------------------------


def cell_key(value: Any) -> str | None:
    """A cell as the text a mapping or a code list compares: a whole number in its short form
    (``999`` for 999.0), other numbers as Python writes them, text without its edge spaces."""
    if value is None or value is pd.NA or (isinstance(value, float) and np.isnan(value)):
        return None
    if isinstance(value, bool | np.bool_):
        return str(bool(value))
    if isinstance(value, int | np.integer):
        return str(int(value))
    if isinstance(value, float | np.floating):
        number = float(value)
        return str(int(number)) if number.is_integer() else repr(number)
    return str(value).strip()


def _typed(values: list[Any], index: pd.Index) -> pd.Series:
    """A column from Python values: booleans, whole numbers (``Int64``), numbers (``float64``)
    or text (``string``), missing kept missing."""
    present = [v for v in values if v is not None and not (isinstance(v, float) and np.isnan(v))]
    if present and all(isinstance(v, bool | np.bool_) for v in present):
        return pd.Series(values, index=index, dtype="boolean")
    if present and all(
        isinstance(v, int | np.integer) and not isinstance(v, bool) for v in present
    ):
        return pd.Series(values, index=index, dtype="Int64")
    if present and all(
        isinstance(v, int | float | np.integer | np.floating) and not isinstance(v, bool)
        for v in present
    ):
        return pd.Series([np.nan if v is None else float(v) for v in values], index=index)
    return pd.Series([None if v is None else str(v) for v in values], index=index, dtype="string")


def _numbers(series: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
        return series.astype("float64")
    return pd.to_numeric(series.astype("string").str.strip(), errors="coerce").astype("float64")


# ---- the catalogue ------------------------------------------------------------------------------


def _to_missing(frame: pd.DataFrame, columns: list[str], params: Mapping[str, Any]) -> pd.DataFrame:
    """Cells equal to one of ``values`` become missing."""
    codes = {cell_key(v) for v in params["values"]}
    out = frame.copy()
    for name in columns:
        hit = frame[name].map(cell_key).isin(codes).to_numpy()
        out[name] = frame[name].mask(hit)
    return out


def _flag_value(frame: pd.DataFrame, columns: list[str], params: Mapping[str, Any]) -> pd.DataFrame:
    """Cells equal to ``value`` mean something else than a number (999: never contacted): a new
    column ``flag`` says so, and the cell becomes missing (not applicable)."""
    (name,) = columns
    code = cell_key(params["value"])
    hit = frame[name].map(cell_key).eq(code).to_numpy()
    out = frame.copy()
    out[params["flag"]] = pd.Series(hit, index=frame.index, dtype="boolean")
    out[name] = frame[name].mask(hit)
    return out


def _map_values(frame: pd.DataFrame, columns: list[str], params: Mapping[str, Any]) -> pd.DataFrame:
    """Each cell found in ``mapping`` (by its text) becomes the mapped value; others stay."""
    mapping = {str(k): v for k, v in params["mapping"].items()}
    out = frame.copy()
    for name in columns:
        values = []
        for cell in frame[name].tolist():
            key = cell_key(cell)
            values.append(mapping.get(key, None if key is None else cell))
        out[name] = _typed(values, frame.index)
    return out


def _cast(frame: pd.DataFrame, columns: list[str], params: Mapping[str, Any]) -> pd.DataFrame:
    """``to``: ``int``, ``float`` or ``text``; a cell that does not convert is refused."""
    out = frame.copy()
    for name in columns:
        cells = frame[name]
        if params["to"] == "text":
            out[name] = _typed([cell_key(c) for c in cells.tolist()], frame.index)
            continue
        numbers = _numbers(cells)
        lost = numbers.isna() & cells.notna()
        if lost.any():
            raise StepRefused(
                "cast_loses_cells", f"{int(lost.sum())} cells of {name} are no number"
            )
        if params["to"] == "int":
            if not (numbers.dropna() == np.round(numbers.dropna())).all():
                raise StepRefused("cast_loses_cells", f"{name} holds numbers that are not whole")
            out[name] = numbers.round().astype("Int64")
        else:
            out[name] = numbers
    return out


def _normalize_text(
    frame: pd.DataFrame, columns: list[str], params: Mapping[str, Any]
) -> pd.DataFrame:
    """Edge spaces removed, inner runs of spaces made one, and ``case`` (``lower``) applied."""
    out = frame.copy()
    for name in columns:
        text = frame[name].astype("string").str.strip().str.replace(r"\s+", " ", regex=True)
        if params.get("case") == "lower":
            text = text.str.lower()
        out[name] = text.where(text != "")
    return out


def _convert_units(
    frame: pd.DataFrame, columns: list[str], params: Mapping[str, Any]
) -> pd.DataFrame:
    """Each number times ``factor`` (thousands to units, pounds to kilograms)."""
    out = frame.copy()
    for name in columns:
        out[name] = _numbers(frame[name]) * float(params["factor"])
    return out


def _clip(frame: pd.DataFrame, columns: list[str], params: Mapping[str, Any]) -> pd.DataFrame:
    """Numbers held between the fixed ``lower`` and ``upper`` bounds (either may be absent)."""
    out = frame.copy()
    for name in columns:
        out[name] = _numbers(frame[name]).clip(lower=params.get("lower"), upper=params.get("upper"))
    return out


def _drop_duplicates(
    frame: pd.DataFrame, columns: list[str], params: Mapping[str, Any]
) -> pd.DataFrame:
    """Rows equal to an earlier row in ``columns`` are dropped; the first stays."""
    return frame.loc[~frame[columns].duplicated(keep="first")]


def _fill_mean(frame: pd.DataFrame, columns: list[str], params: Mapping[str, Any]) -> pd.DataFrame:
    """Missing numbers filled with the column's mean: it learns from the other rows."""
    out = frame.copy()
    for name in columns:
        numbers = _numbers(frame[name])
        out[name] = numbers.fillna(numbers.mean())
    return out


def _standardize(
    frame: pd.DataFrame, columns: list[str], params: Mapping[str, Any]
) -> pd.DataFrame:
    """Numbers less their mean over their standard deviation: it learns from the other rows."""
    out = frame.copy()
    for name in columns:
        numbers = _numbers(frame[name])
        spread = numbers.std()
        out[name] = (numbers - numbers.mean()) / (spread if spread else 1.0)
    return out


def _frequency_encode(
    frame: pd.DataFrame, columns: list[str], params: Mapping[str, Any]
) -> pd.DataFrame:
    """Each level replaced by its share of the rows: it learns from the other rows."""
    out = frame.copy()
    for name in columns:
        keys = frame[name].map(cell_key)
        out[name] = keys.map(keys.value_counts(normalize=True)).astype("float64")
    return out


@dataclass(frozen=True)
class Kind:
    apply: Callable[[pd.DataFrame, list[str], Mapping[str, Any]], pd.DataFrame]
    step_class: StepClass
    params: tuple[str, ...] = ()
    on_outcome: bool = False  # may change the outcome's own type or codes
    learns: bool = False  # learns from the other rows, whatever the locality test says


CATALOGUE: dict[str, Kind] = {
    "to_missing": Kind(_to_missing, "value", ("values",)),
    "flag_value": Kind(_flag_value, "value", ("value", "flag")),
    "map_values": Kind(_map_values, "value", ("mapping",), on_outcome=True),
    "cast": Kind(_cast, "format", ("to",), on_outcome=True),
    "normalize_text": Kind(_normalize_text, "format", (), on_outcome=True),
    "convert_units": Kind(_convert_units, "value", ("factor",)),
    "clip": Kind(_clip, "value", ()),
    "drop_duplicates": Kind(_drop_duplicates, "rows", ()),
    "fill_mean": Kind(_fill_mean, "value", (), learns=True),
    "standardize": Kind(_standardize, "value", (), learns=True),
    "frequency_encode": Kind(_frequency_encode, "value", (), learns=True),
}


# ---- what a step is -----------------------------------------------------------------------------


def spec(
    kind: str,
    columns: list[str],
    params: Mapping[str, Any] | None,
    frame_columns: list[str],
    outcome: str | None,
    derived_from: list[str] | None = None,
) -> tuple[StepClass, dict[str, Any]]:
    """The class of a step and its parameters, after checking the step against the catalogue and
    the outcome rule. Raises ``StepRefused`` or ``OutcomeUsed`` with the reason."""
    if kind not in CATALOGUE:
        raise StepRefused("unknown_kind", f"no step {kind}; one of {', '.join(CATALOGUE)}")
    entry = CATALOGUE[kind]
    params = dict(params or {})
    missing = [n for n in entry.params if n not in params]
    if missing:
        raise StepRefused("missing_params", f"{kind} needs {', '.join(missing)}")
    if not columns:
        raise StepRefused("no_columns", f"{kind} names no column")
    absent = [c for c in columns if c not in frame_columns]
    if absent:
        raise StepRefused("no_column", f"no column {absent[0]}")
    if kind == "flag_value" and (len(columns) != 1 or params["flag"] in frame_columns):
        raise StepRefused("bad_flag", "flag_value takes one column and a new column name")
    outcome_rule(kind, columns, params, outcome, derived_from or [])
    step_class: StepClass = (
        "outcome" if outcome is not None and outcome in columns else (entry.step_class)
    )
    return step_class, params


def outcome_rule(
    kind: str,
    columns: list[str],
    params: Mapping[str, Any],
    outcome: str | None,
    derived_from: list[str],
) -> None:
    """No step is chosen by the outcome: its parameters are not computed from it, it names it as
    no column to read, and only a change of the outcome's own type or codes touches it."""
    if outcome is None:
        return
    if outcome in derived_from:
        raise OutcomeUsed(
            "params_from_outcome",
            f"the parameters of this {kind} step were computed from the outcome {outcome}: "
            "cleaning is never chosen by its relation with the outcome",
        )
    for name in REFERENCE_PARAMS:
        if params.get(name) == outcome:
            raise OutcomeUsed(
                "reads_outcome",
                f"this {kind} step reads the outcome {outcome} through '{name}': cleaning is "
                "never chosen by its relation with the outcome",
            )
    if outcome in columns:
        if columns != [outcome] or not CATALOGUE[kind].on_outcome:
            raise OutcomeUsed(
                "changes_outcome",
                f"a {kind} step may not change the outcome {outcome}: only a change of its own "
                "type or codes (map_values, cast, normalize_text) on it alone is allowed",
            )
        if kind == "map_values":
            targets = [cell_key(v) for v in params["mapping"].values()]
            if len(set(targets)) != len(targets):
                raise OutcomeUsed(
                    "merges_outcome_classes",
                    f"this mapping merges classes of the outcome {outcome}: only a recoding "
                    "that keeps every class apart is allowed",
                )


def apply_step(frame: pd.DataFrame, step: Mapping[str, Any], outcome: str | None) -> pd.DataFrame:
    """``step`` (``kind``, ``columns``, ``params``) on ``frame``. A step that is not of class
    ``outcome`` never sees the outcome; its cells follow their rows back."""
    entry = CATALOGUE[step["kind"]]
    columns, params = list(step["columns"]), step.get("params", {})
    if outcome is None or outcome not in frame.columns:
        return entry.apply(frame, columns, params)
    if step.get("step_class") == "outcome":
        changed = entry.apply(frame[[outcome]], columns, params)
        out = frame.copy()
        out[outcome] = changed[outcome]
        return out
    hidden = frame.drop(columns=[outcome])
    changed = entry.apply(hidden, columns, params)
    out = changed.copy()
    position = list(frame.columns).index(outcome)
    out.insert(min(position, out.shape[1]), outcome, frame.loc[changed.index, outcome])
    return out


def apply_recipe(
    frame: pd.DataFrame, recipe: list[Mapping[str, Any]], outcome: str | None
) -> pd.DataFrame:
    out = frame
    for step in recipe:
        out = apply_step(out, step, outcome)
    return out


# ---- row locality -------------------------------------------------------------------------------


def _text(value: Any) -> str:
    return unicodedata.normalize("NFC", str(value)).strip()


def same_cells(a: pd.Series, b: pd.Series) -> np.ndarray:
    """True for each pair of cells equal by meaning: both missing, numbers within a tolerance, or
    the same text once edge spaces are removed."""
    left, right = a.astype(object).tolist(), b.astype(object).tolist()
    out = np.zeros(len(left), dtype=bool)
    for i, (x, y) in enumerate(zip(left, right, strict=True)):
        x_missing, y_missing = cell_key(x) is None, cell_key(y) is None
        if x_missing or y_missing:
            out[i] = x_missing and y_missing
            continue
        numeric = (int, float, np.integer, np.floating)
        if isinstance(x, numeric) and isinstance(y, numeric) and not isinstance(x, bool):
            out[i] = bool(np.isclose(float(x), float(y), rtol=RTOL, atol=ATOL))
        else:
            out[i] = _text(x) == _text(y)
    return out


def locality(
    step: Mapping[str, Any],
    frame: pd.DataFrame,
    outcome: str | None,
    *,
    seed: int,
    trials: int = LOCALITY_TRIALS,
    sample: int = LOCALITY_SAMPLE,
    apply: Callable[[pd.DataFrame, Mapping[str, Any], str | None], pd.DataFrame] | None = None,
) -> dict[str, Any]:
    """Whether ``step`` gives each row of ``frame`` the same result in any company. ``local`` is
    None for a step that adds or drops rows: its effect on the rows is measured instead.
    ``apply`` replaces ``apply_step`` for what is not a step of the catalogue (a feature)."""
    apply = apply or apply_step
    if step.get("step_class") == "rows":
        return {"local": None, "reason": "rows_step_measured_by_impact"}
    rng = np.random.default_rng(seed)
    table = (
        frame
        if len(frame) <= sample
        else frame.iloc[np.sort(rng.choice(len(frame), sample, replace=False))]
    )
    full = apply(table, step, outcome)
    compared = 0
    for trial in range(trials):
        positions = np.sort(
            np.random.default_rng(seed + trial + 1).choice(
                len(table), max(1, len(table) // 2), replace=False
            )
        )
        part = apply(table.iloc[positions], step, outcome)
        common = part.index.intersection(full.index)
        for name in part.columns:
            same = same_cells(full.loc[common, name], part.loc[common, name])
            compared += len(same)
            if not same.all():
                return {
                    "local": False,
                    "reason": "learns_from_other_rows",
                    "column": str(name),
                    "rows_differing": int((~same).sum()),
                    "trial": trial,
                    "trials": trials,
                    "rows": len(table),
                }
    return {"local": True, "trials": trials, "rows": len(table), "cells_compared": compared}
