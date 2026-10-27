"""The cleaning recipe: a short list of reversible steps, each tied to a found anomaly."""

from __future__ import annotations

import hashlib
from collections.abc import Collection, Mapping

import pandas as pd
from pydantic import BaseModel, Field

from logos_dataset.data.checks import DataCheck, failing_mask
from logos_dataset.data.harmonise import normalise_text

STEP_KINDS = ("set_missing_codes", "normalise_text", "cast", "set_invalid_missing")
_QUESTION_ROLES = ("outcome", "exposure")
_PLAN_CHOICE = "selecting rows or cutting values is a plan choice, recorded as a plan requirement"
_QUESTION_CUT = "cleaning never cuts values of a question variable; recorded as a plan requirement"


class RecipeStep(BaseModel):
    kind: str
    column: str
    cites: str  # the anomaly id this step answers
    codes: list[str] = Field(default_factory=list)
    type: str | None = None
    check_id: str | None = None


class PlanRequirement(BaseModel):
    column: str
    what: str
    reason: str
    anomaly_id: str


def recipe_refusal(
    step: RecipeStep, anomaly_ids: Collection[str], roles: Mapping[str, str]
) -> str | None:
    """The reason a step is not allowed, or None."""
    if step.kind not in STEP_KINDS:
        return _PLAN_CHOICE
    if step.cites not in anomaly_ids:
        return f"anomaly {step.cites} does not exist"
    if step.kind == "set_invalid_missing" and roles.get(step.column) in _QUESTION_ROLES:
        return _QUESTION_CUT
    return None


def refusal_requirement(step: RecipeStep, reason: str) -> PlanRequirement | None:
    """The plan requirement to store for a refusal that is a plan choice; None for others."""
    if reason not in (_PLAN_CHOICE, _QUESTION_CUT):
        return None
    return PlanRequirement(
        column=step.column, what=f"{step.kind} on {step.column}", reason=reason,
        anomaly_id=step.cites,
    )


_CASTS = {"int": "Int64", "float": "float64", "string": "string", "category": "category"}


def _cast(series: pd.Series, type_: str | None) -> pd.Series:
    if type_ in ("int", "float"):
        numbers = pd.to_numeric(series, errors="coerce")
        return numbers.astype(_CASTS[type_])
    if type_ == "datetime":
        return pd.to_datetime(series, errors="coerce")
    if type_ in _CASTS:
        return series.astype(_CASTS[type_])
    raise ValueError(f"unknown cast type {type_!r}")


def apply_recipe(
    frame: pd.DataFrame,
    steps: list[RecipeStep],
    checks: Mapping[str, DataCheck] | None = None,
) -> pd.DataFrame:
    """A cleaned copy. ``checks`` holds the checks that ``set_invalid_missing`` steps name."""
    out = frame.copy()
    for step in steps:
        if step.kind == "set_missing_codes":
            codes = set(step.codes)
            out[step.column] = out[step.column].mask(out[step.column].astype(str).isin(codes))
        elif step.kind == "normalise_text":
            out[step.column] = out[step.column].map(
                lambda v: normalise_text(v) if isinstance(v, str) else v
            )
        elif step.kind == "cast":
            out[step.column] = _cast(out[step.column], step.type)
        elif step.kind == "set_invalid_missing":
            check = (checks or {}).get(step.check_id or "")
            if check is None or check.kind not in ("range", "levels"):
                raise ValueError(f"step needs a range or levels check, got {step.check_id!r}")
            if check.columns != [step.column]:
                raise ValueError(f"check {check.id} is not on column {step.column}")
            out[step.column] = out[step.column].mask(failing_mask(out, check))
        else:
            raise ValueError(f"unknown step kind {step.kind!r}")
    return out


def frame_hash(frame: pd.DataFrame) -> str:
    """SHA-256 over column names, dtypes and the hash of every cell and index value."""
    digest = hashlib.sha256()
    digest.update("\x1f".join(map(str, frame.columns)).encode())
    digest.update("\x1f".join(str(t) for t in frame.dtypes).encode())
    digest.update(pd.util.hash_pandas_object(frame, index=True).to_numpy().tobytes())
    return digest.hexdigest()
