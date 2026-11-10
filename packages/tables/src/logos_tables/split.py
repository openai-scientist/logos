"""The exploration split: which rows a stage may look at before the plan is sealed."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd
from logos_contract.artifacts import Split

from logos_tables.masks import number_text
from logos_tables.options import ProfileOptions

EXPLORATION, CONFIRMATION, RESERVE = 0, 1, 2
PART_NAMES = {EXPLORATION: "exploration", CONFIRMATION: "confirmation", RESERVE: "reserve"}


def split_seed(sha256: str) -> int:
    """The seed of a table: the first eight hex digits of the sha256 of its file."""
    return int(sha256[:8], 16)


def coarsest_unit(repeated: Sequence[Mapping[str, Any]]) -> str | None:
    """The column that splits the table by unit among ``repeated_units``: the one with the fewest
    units, the first by name on a tie; None when no column repeats."""
    if not repeated:
        return None
    return str(min(repeated, key=lambda u: (int(u["n_units"]), str(u["column"])))["column"])


def _unit_text(cell: object) -> str | None:
    """A unit cell as text: stripped, a number written ``7.0`` as ``7``; None when it is missing."""
    if cell is None or (not isinstance(cell, str) and pd.isna(cell)):
        return None
    text = str(cell).strip()
    if not text:
        return None
    try:
        number = float(text)
    except ValueError:
        return text
    return number_text(number) if math.isfinite(number) else text


def unit_numbers(units: pd.Series) -> tuple[np.ndarray, int]:
    """The unit of each row as a number and the count of units. The distinct units are numbered in
    the sorted order of their text; a row with a missing unit is a unit of its own, numbered after
    them in row order."""
    texts = [_unit_text(cell) for cell in units]
    distinct = {text: number for number, text in enumerate(sorted({t for t in texts if t}))}
    count = len(distinct)
    numbers = np.empty(len(texts), dtype=np.int64)
    for row, text in enumerate(texts):
        if text is None:
            numbers[row] = count
            count += 1
        else:
            numbers[row] = distinct[text]
    return numbers, count


def exploration_mask(n_rows: int, split: Split, units: pd.Series | None = None) -> np.ndarray:
    """True for the exploration rows. The same seed and size give the same rows in any step. A
    split by unit draws once per unit, so ``units`` (the unit column) is needed and every row of
    a unit gets its unit's part."""
    if split.method != "by_unit":
        return np.random.default_rng(split.seed).random(n_rows) < split.exploration_fraction
    if units is None or len(units) != n_rows:
        raise ValueError("a split by unit needs the unit column of every row")
    numbers, count = unit_numbers(units)
    return (np.random.default_rng(split.seed).random(count) < split.exploration_fraction)[numbers]


def mask_sha256(mask: np.ndarray) -> str:
    """The digest of a mask: sha256 of its bits packed eight to a byte."""
    return hashlib.sha256(np.packbits(mask).tobytes()).hexdigest()


def make_split(
    sha256: str, n_rows: int, options: ProfileOptions, unit: pd.Series | None = None
) -> Split:
    """The split of a table of ``n_rows`` rows, counted from the mask itself. With ``unit`` (the
    unit column, named by its series) the rows of a unit stay in one part."""
    draft = Split(
        method="random_rows" if unit is None else "by_unit",
        unit_column=None if unit is None else str(unit.name),
        seed=split_seed(sha256),
        exploration_fraction=options.exploration_fraction,
        n_exploration=0,
        n_confirmation=0,
    )
    mask = exploration_mask(n_rows, draft, unit)
    n_exploration = int(mask.sum())
    return draft.model_copy(
        update={
            "n_exploration": n_exploration,
            "n_confirmation": n_rows - n_exploration,
            "mask_sha256": mask_sha256(mask),
        }
    )


def _part_draw(count: int, seed: int, fractions: Mapping[str, float]) -> np.ndarray:
    """A part label for each of ``count`` draws: the exploration draw first, then the reserve
    draw, seeded with the pair (seed, 1), among the rest."""
    labels = np.full(count, CONFIRMATION, dtype=np.int8)
    explore = fractions.get("exploration", 0.0)
    reserve = fractions.get("reserve", 0.0)
    if explore:
        is_exploration = np.random.default_rng(seed).random(count) < explore
        labels[is_exploration] = EXPLORATION
    else:
        is_exploration = np.zeros(count, dtype=bool)
    if reserve:
        share = reserve / (1 - explore)
        draw = np.random.default_rng([seed, 1]).random(count) < share
        labels[draw & ~is_exploration] = RESERVE
    return labels


def split_labels(
    n_rows: int,
    seed_sha256: str,
    fractions: Mapping[str, float],
    units: pd.Series | None = None,
) -> np.ndarray:
    """A part label per row. The exploration rows are those of ``exploration_mask``. With
    ``units`` (the unit column of every row) each unit is drawn once and keeps all its rows in one
    part."""
    seed = split_seed(seed_sha256)
    if units is None:
        return _part_draw(n_rows, seed, fractions)
    if len(units) != n_rows:
        raise ValueError("the unit column and the table differ in length")
    numbers, count = unit_numbers(units)
    return _part_draw(count, seed, fractions)[numbers]


def mask_digest(labels: np.ndarray) -> str:
    """The digest of a part-label array: sha256 of its int8 bytes."""
    return hashlib.sha256(np.ascontiguousarray(labels, dtype=np.int8).tobytes()).hexdigest()
