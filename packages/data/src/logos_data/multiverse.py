"""The cleaning multiverse, at its smallest: the main numbers of a data version under every
combination of the reasonable recipes its branches offer.

A branch answers a finding a second way (999 as missing, or as "never contacted"). Each finding
with branches is a choice between the main recipe and each branch; a universe takes one option
per choice: the main recipe, with the steps a chosen branch replaced taken out and the branch's
own steps added. At most ``CAP`` universes are computed; more is a limitation.

The numbers are the rows, the missing share and, for each column whose role is confirmed (every
column but the outcome while none is), its missing share and its median, on the exploration rows
(all rows with no seal). The outcome is never read: the steps run without it and its column is
dropped. A number that moves much between universes is a limitation."""

from __future__ import annotations

import itertools
import math
from typing import Any

import pandas as pd

from logos_data.cleaning import MAIN, Cleaning
from logos_data.objects import Column, Multiverse
from logos_data.params import Params
from logos_data.rebuild import recipe_sha256
from logos_data.steps import apply_recipe

#: The cap and the shifts are fields of ``Params``; the names stay for their readers.
_P = Params()
CAP = _P.universe_cap
#: How much a number may move between universes before it is a limitation.
ROWS_SHIFT = _P.rows_shift
MISSING_SHIFT = _P.missing_shift
MEDIAN_SHIFT = _P.median_shift


def _choices(cleaning: Cleaning) -> list[dict[str, Any]]:
    """One choice per finding with branches (a branch with no finding is a choice of its own)."""
    points: dict[str, list[str]] = {}
    for b in cleaning.branches():
        points.setdefault(b.finding or f"branch:{b.name}", []).append(b.name)
    return [{"finding": k, "options": [MAIN, *names]} for k, names in points.items()]


def _own(cleaning: Cleaning, name: str) -> tuple[list[dict[str, Any]], set[str]]:
    """The steps a branch adds to its parent, and the parent's steps it replaced."""
    branch = cleaning._branch(name)
    assert branch is not None
    parent = {e["step"] for e in cleaning.clean_version(branch.parent).recipe}
    recipe = cleaning.recipe(name)
    mine = {e["step"] for e in recipe}
    return [e for e in recipe if e["step"] not in parent], parent - mine


def _recipe(cleaning: Cleaning, picked: tuple[str, ...]) -> list[dict[str, Any]]:
    added: list[dict[str, Any]] = []
    removed: set[str] = set()
    for name in picked:
        if name != MAIN:
            own, replaced = _own(cleaning, name)
            added += own
            removed |= replaced
    return [e for e in cleaning.recipe(MAIN) if e["step"] not in removed] + added


def _columns(cleaning: Cleaning) -> tuple[list[str], bool]:
    """The columns whose role is confirmed, but the outcome; every other column when none is."""
    outcome = cleaning.outcome
    known = [
        c
        for c in cleaning.record.items(Column)
        if cleaning.version.id in c.based_on and c.name != outcome  # type: ignore[attr-defined]
    ]
    confirmed = [c.name for c in known if c.role_confirmed]  # type: ignore[attr-defined]
    if confirmed:
        return confirmed, True
    return [str(c) for c in cleaning.frame.columns if c != outcome], False


def _numbers(frame: pd.DataFrame, columns: list[str]) -> dict[str, Any]:
    present = [c for c in columns if c in frame.columns]
    cells = frame[present]
    out: dict[str, Any] = {
        "rows": len(frame),
        "missing_share": float(cells.isna().to_numpy().mean()) if cells.size else 0.0,
        "columns": {},
    }
    for name in present:
        values = frame[name]
        entry: dict[str, Any] = {"missing_share": float(values.isna().mean()) if len(values) else 0}
        numbers = pd.to_numeric(values, errors="coerce")
        if pd.api.types.is_numeric_dtype(values) and not pd.api.types.is_bool_dtype(values):
            median = numbers.median()
            entry["median"] = None if pd.isna(median) else float(median)
        out["columns"][name] = entry
    return out


def _moved(values: list[float | None], relative: bool, limit: float) -> bool:
    if any(v is None for v in values):
        return not all(v is None for v in values)
    low, high = min(values), max(values)  # type: ignore[type-var]
    if not relative:
        return high - low > limit
    scale = max(abs(low), abs(high))  # type: ignore[arg-type]
    return scale > 0 and (high - low) / scale > limit


def _limitations(universes: list[dict[str, Any]], columns: list[str]) -> list[dict[str, Any]]:
    numbers = [u["numbers"] for u in universes]
    out: list[dict[str, Any]] = []

    def note(number: str, values: list, column: str | None = None) -> None:
        shown = [v for v in values if v is not None]
        out.append(
            {
                "kind": "multiverse",
                "number": number,
                **({"column": column} if column else {}),
                "low": min(shown) if shown else None,
                "high": max(shown) if shown else None,
            }
        )

    rows = [n["rows"] for n in numbers]
    if _moved(rows, True, ROWS_SHIFT):
        note("rows", rows)
    missing = [n["missing_share"] for n in numbers]
    if _moved(missing, False, MISSING_SHIFT):
        note("missing_share", missing)
    for name in columns:
        entries = [n["columns"].get(name, {}) for n in numbers]
        share = [e.get("missing_share") for e in entries]
        if _moved(share, False, MISSING_SHIFT):
            note("missing_share", share, name)
        if any("median" in e for e in entries):
            medians = [e.get("median") for e in entries]
            if _moved(medians, True, MEDIAN_SHIFT):
                note("median", medians, name)
    return out


def multiverse(cleaning: Cleaning, cap: int = CAP) -> Multiverse:
    """The main numbers under every combination of the branches' recipes, recorded."""
    choices = _choices(cleaning)
    combinations = math.prod(len(c["options"]) for c in choices)
    columns, confirmed = _columns(cleaning)
    universes: list[dict[str, Any]] = []
    for picked in itertools.islice(itertools.product(*(c["options"] for c in choices)), cap):
        recipe = _recipe(cleaning, picked)
        frame = apply_recipe(cleaning.frame, recipe, cleaning.outcome)
        frame = cleaning.exploration(frame)
        if cleaning.outcome in frame.columns:
            frame = frame.drop(columns=[cleaning.outcome])
        universes.append(
            {
                "choice": {c["finding"]: name for c, name in zip(choices, picked, strict=True)},
                "recipe_sha256": recipe_sha256(recipe),
                "steps": [e["step"] for e in recipe],
                "numbers": _numbers(frame, columns),
            }
        )
    limitations = _limitations(universes, columns)
    if combinations > cap:
        limitations.append(
            {"kind": "multiverse_capped", "combinations": combinations, "computed": cap}
        )
    made = Multiverse(
        dataset_version=cleaning.version.id,
        choices=choices,
        combinations=combinations,
        cap=cap,
        universes=universes,
        columns=columns if confirmed else [],
        limitations=limitations,
        based_on=[cleaning.version.id, *(b.id for b in cleaning.branches())],
    )
    return cleaning._append(made)  # type: ignore[return-value]
