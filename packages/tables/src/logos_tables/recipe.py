"""The cleaning recipe: a short list of reversible steps, each tied to a found anomaly, and the
function that applies it to a frame."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from typing import Any

import pandas as pd
from pydantic import BaseModel, Field

from logos_tables.checks import DataCheck, failing_mask
from logos_tables.harmonise import normalise_text
from logos_tables.masks import coded_cells


class RecipeError(ValueError):
    """A step that cannot apply; the message names steps, checks and columns, never a value."""


class RecipeStep(BaseModel):
    kind: str
    column: str
    cites: str  # the anomaly id this step answers
    codes: list[str] = Field(default_factory=list)
    type: str | None = None
    check_id: str | None = None


DROP_DUPLICATES = "drop_duplicate_rows"  # ``column`` names the key column; it takes no part
# ``codes`` names words of ``column`` that are answers, not missing cells. ``as_missing`` reads
# the step before it masks the table, so applying it changes nothing.
KEEP_WORD = "keep_word_as_level"

_CASTS = {"int": "Int64", "float": "float64", "string": "string", "category": "category"}


def _cast(series: pd.Series, type_: str | None) -> pd.Series:
    if type_ in ("int", "float"):
        numbers = pd.to_numeric(series, errors="coerce")
        return numbers.astype(_CASTS[type_])
    if type_ == "datetime":
        return pd.to_datetime(series, errors="coerce")
    if type_ in _CASTS:
        return series.astype(_CASTS[type_])
    raise RecipeError(f"unknown cast type {type_!r}")


def _tidied_levels(check: DataCheck) -> DataCheck:
    """``check`` with its levels spelled as the cells a ``normalise_text`` step left: a rule lists
    the levels as the file spells them."""
    if check.kind != "levels":
        return check
    allowed = [normalise_text(str(v)) for v in check.params.get("allowed", [])]
    return check.model_copy(update={"params": {**check.params, "allowed": allowed}})


def apply_recipe(
    frame: pd.DataFrame,
    steps: list[RecipeStep],
    checks: Mapping[str, DataCheck] | None = None,
    *,
    preserve_index: bool = False,
) -> pd.DataFrame:
    """A cleaned copy. ``checks`` holds the checks that ``set_invalid_missing`` steps name."""
    out = frame.copy()
    tidied: set[str] = set()
    for step in steps:
        if step.kind == "set_missing_codes":
            # the code -99 is also the cell -99.0, and " -99 " in a text column
            out[step.column] = out[step.column].mask(coded_cells(out[step.column], step.codes))
        elif step.kind == "normalise_text":
            out[step.column] = out[step.column].map(
                lambda v: normalise_text(v) if isinstance(v, str) else v
            )
            tidied.add(step.column)
        elif step.kind == "cast":
            out[step.column] = _cast(out[step.column], step.type)
        elif step.kind == DROP_DUPLICATES:
            # only a row equal to an earlier row in every column goes; rows that share a key but
            # differ in a value are repeated units and stay
            out = out.drop_duplicates()
            if not preserve_index:
                out = out.reset_index(drop=True)
        elif step.kind == KEEP_WORD:
            if not step.codes:
                raise RecipeError(f"step {KEEP_WORD} on column {step.column} names no word")
        elif step.kind == "set_invalid_missing":
            check = (checks or {}).get(step.check_id or "")
            if check is None or check.kind not in ("range", "levels"):
                raise RecipeError(f"step needs a range or levels check, got {step.check_id!r}")
            if check.columns != [step.column]:
                raise RecipeError(f"check {check.id} is not on column {step.column}")
            if step.column in tidied:
                check = _tidied_levels(check)
            out[step.column] = out[step.column].mask(failing_mask(out, check))
        else:
            raise RecipeError(f"unknown step kind {step.kind!r}")
    return out


def kept_words(steps: Sequence[Mapping[str, Any]]) -> dict[str, list[str]]:
    """The words each column keeps as answers, from the ``keep_word_as_level`` steps."""
    kept: dict[str, list[str]] = {}
    for step in steps:
        if step.get("kind") == KEEP_WORD and isinstance(step.get("column"), str):
            kept.setdefault(step["column"], []).extend(map(str, step.get("codes") or []))
    return kept


def frame_hash(frame: pd.DataFrame) -> str:
    """SHA-256 over column names, dtypes and the hash of every cell and index value."""
    digest = hashlib.sha256()
    digest.update("\x1f".join(map(str, frame.columns)).encode())
    digest.update("\x1f".join(str(t) for t in frame.dtypes).encode())
    digest.update(pd.util.hash_pandas_object(frame, index=True).to_numpy().tobytes())
    return digest.hexdigest()
