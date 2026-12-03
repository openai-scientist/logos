"""The exploration split: which rows a stage may look at before the plan is sealed."""

from __future__ import annotations

import hashlib
import math
import weakref
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd
from logos_contract.artifacts import Split

from logos_tables.masks import number_text
from logos_tables.options import ProfileOptions
from logos_tables.profiling import is_id_name
from logos_tables.quality import copy_classes

EXPLORATION, CONFIRMATION, RESERVE = 0, 1, 2
COPY_RULE = "identity"  # rows draw together only as exact duplicates; stored in every new split
LEGACY_COPY_RULE = "pattern"  # a split that names no rule was drawn with a shared pattern
PART_NAMES = {EXPLORATION: "exploration", CONFIRMATION: "confirmation", RESERVE: "reserve"}


def split_seed(sha256: str) -> int:
    """The seed of a table: the first eight hex digits of the sha256 of its file."""
    return int(sha256[:8], 16)


def coarsest_unit(repeated: Sequence[Mapping[str, Any]], min_units: int = 0) -> str | None:
    """The column that splits the table by unit among ``repeated_units``: the one with the fewest
    units, the first by name on a tie, among those with at least ``min_units`` units; None when
    none qualifies."""
    eligible = [u for u in repeated if int(u["n_units"]) >= min_units]
    if not eligible:
        return None
    return str(min(eligible, key=lambda u: (int(u["n_units"]), str(u["column"])))["column"])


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


_last_classes: tuple[weakref.ref[pd.DataFrame], tuple[str, ...], np.ndarray | None] | None = None


def _legacy_skip(
    frame: pd.DataFrame, units: pd.Series | None, outcomes: Sequence[str]
) -> list[str]:
    """The columns the legacy rule left out of telling a copy: row identifiers, the unit column
    and the outcomes."""
    skip = [str(c) for c in frame.columns if is_id_name(str(c))]
    if units is not None and units.name is not None:
        skip.append(str(units.name))
    return [*skip, *outcomes]


def _classes_of(
    frame: pd.DataFrame, outcomes: Sequence[str], units: pd.Series | None, copy_rule: str
) -> np.ndarray | None:
    """The copy classes of ``frame`` under ``copy_rule`` (the split must not depend on an
    outcome's values, so the outcomes are left out), kept for the last table asked, so that the
    several split calls on one table check its copies once. A table is not changed between split
    calls. The legacy rule exists only to rebuild a split stored before the identity rule."""
    global _last_classes
    legacy = copy_rule == LEGACY_COPY_RULE
    key = tuple(_legacy_skip(frame, units, outcomes) if legacy else outcomes)
    last = _last_classes
    if last is not None and last[0]() is frame and last[1] == (copy_rule, *key):
        return last[2]
    classes = copy_classes(frame, key, keep_unique=not legacy)
    _last_classes = (weakref.ref(frame), (copy_rule, *key), classes)
    return classes


def draw_numbers(
    n_rows: int,
    units: pd.Series | None = None,
    frame: pd.DataFrame | None = None,
    outcomes: Sequence[str] = (),
    copy_rule: str = COPY_RULE,
) -> tuple[np.ndarray, int]:
    """The draw of each row as a number and the count of numbers. A row is its own draw, and the
    rows of a unit share one (``unit_numbers``). With ``frame`` (the table, to tell copies) rows
    that are exact duplicates of each other in every column but ``outcomes`` (the row id and the
    unit column included) also share a draw, and so do the units they sit in. A shared pattern of
    covariates under distinct ids is not a copy. A table with no unit and no copy numbers its rows
    in order. ``copy_rule`` is the rule the split was stored with."""
    if units is not None and len(units) != n_rows:
        raise ValueError("the unit column and the table differ in length")
    if frame is not None and len(frame) != n_rows:
        raise ValueError("the table and its length differ")
    numbers, count = unit_numbers(units) if units is not None else (np.arange(n_rows), n_rows)
    if frame is None:
        return numbers, count
    classes = _classes_of(frame, outcomes, units, copy_rule)
    if classes is None:
        return numbers, count
    lowest = pd.Series(numbers).groupby(classes).transform("min").to_numpy()
    parent = list(range(count))

    def root(node: int) -> int:
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    for a, b in np.unique(np.column_stack([numbers, lowest])[numbers != lowest], axis=0):
        ra, rb = root(int(a)), root(int(b))
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)
    shared = np.array([root(i) for i in range(count)], dtype=np.int64)
    return shared[numbers], count


def exploration_mask(
    n_rows: int, split: Split, units: pd.Series | None = None, frame: pd.DataFrame | None = None
) -> np.ndarray:
    """True for the exploration rows. The same seed and size give the same rows in any step. A
    split by unit draws once per unit, so ``units`` (the unit column) is needed and every row of
    a unit gets its unit's part. With ``frame`` copies get one draw (``draw_numbers``)."""
    if split.method == "by_unit" and (units is None or len(units) != n_rows):
        raise ValueError("a split by unit needs the unit column of every row")
    if split.method != "by_unit":
        units = None
    numbers, count = draw_numbers(n_rows, units, frame, (), split.copy_rule or LEGACY_COPY_RULE)
    return (np.random.default_rng(split.seed).random(count) < split.exploration_fraction)[numbers]


def mask_sha256(mask: np.ndarray) -> str:
    """The digest of a mask: sha256 of its bits packed eight to a byte."""
    return hashlib.sha256(np.packbits(mask).tobytes()).hexdigest()


def make_split(
    sha256: str,
    n_rows: int,
    options: ProfileOptions,
    unit: pd.Series | None = None,
    frame: pd.DataFrame | None = None,
) -> Split:
    """The split of a table of ``n_rows`` rows, counted from the mask itself. With ``unit`` (the
    unit column, named by its series) the rows of a unit stay in one part; with ``frame`` copies
    stay together too."""
    draft = Split(
        method="random_rows" if unit is None else "by_unit",
        unit_column=None if unit is None else str(unit.name),
        copy_rule=COPY_RULE,
        seed=split_seed(sha256),
        exploration_fraction=options.exploration_fraction,
        n_exploration=0,
        n_confirmation=0,
    )
    mask = exploration_mask(n_rows, draft, unit, frame)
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
    if not (0 <= explore <= 1 and 0 <= reserve <= 1 and explore + reserve <= 1):
        raise ValueError("each fraction of a split is in [0, 1] and together they are at most 1")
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
    frame: pd.DataFrame | None = None,
    outcomes: Sequence[str] = (),
    copy_rule: str = COPY_RULE,
) -> np.ndarray:
    """A part label per row. With no ``outcomes``, the exploration rows are those of
    ``exploration_mask``. With ``units`` (the unit column of every row) each unit is drawn once and
    keeps all its rows in one part. With ``frame`` (the table) rows that are copies of each other
    are drawn once too, and the values of ``outcomes`` take no part in telling a copy."""
    seed = split_seed(seed_sha256)
    if units is None and frame is None:
        return _part_draw(n_rows, seed, fractions)
    numbers, count = draw_numbers(n_rows, units, frame, outcomes, copy_rule)
    return _part_draw(count, seed, fractions)[numbers]


def split_copy_rule(split: Mapping[str, Any]) -> str:
    """The rule that drew a stored split: the one it names, the legacy rule when it names none."""
    return str(split.get("copy_rule") or LEGACY_COPY_RULE)


def snapshot_unit(split: Mapping[str, Any]) -> str | None:
    """The unit column a snapshot's split kept whole: set only for a split by unit."""
    return (split.get("unit_column") or None) if split.get("method") == "by_unit" else None


def snapshot_labels(frame: pd.DataFrame, split: Mapping[str, Any], sha256: str) -> np.ndarray:
    """A part label per row of ``frame`` as the snapshot's ``split`` (method, unit column,
    fractions, outcomes) drew it, seeded by the table's ``sha256``. ``ValueError`` when the split
    is by a unit column the table lacks."""
    unit = snapshot_unit(split)
    if unit is not None and unit not in frame.columns:
        raise ValueError("the split is by a unit column the table lacks")
    return split_labels(
        len(frame),
        sha256,
        split["fractions"],
        frame[unit] if unit else None,
        frame,
        split.get("outcomes") or [],
        split_copy_rule(split),
    )


def parts_shared(
    labels: np.ndarray,
    units: pd.Series | None = None,
    frame: pd.DataFrame | None = None,
    outcomes: Sequence[str] = (),
    copy_rule: str = COPY_RULE,
) -> dict[str, int]:
    """How many units and how many sets of copies have rows in more than one part of ``labels``.
    Both are 0 for a split made by ``split_labels`` with the same ``units``, ``frame`` and
    ``outcomes``."""
    crossing = {"units": 0, "copies": 0}
    parts = pd.Series(labels)
    if units is not None:
        numbers, _ = unit_numbers(units)
        crossing["units"] = int((parts.groupby(numbers).nunique() > 1).sum())
    if frame is not None:
        classes = _classes_of(frame, outcomes, units, copy_rule)
        if classes is not None:
            crossing["copies"] = int((parts.groupby(classes).nunique() > 1).sum())
    return crossing


def mask_digest(labels: np.ndarray) -> str:
    """The digest of a part-label array: sha256 of its int8 bytes."""
    return hashlib.sha256(np.ascontiguousarray(labels, dtype=np.int8).tobytes()).hexdigest()


def split_digests(labels: np.ndarray) -> set[str]:
    """The digests a run may record for these part labels: of the labels (``mask_digest``), and,
    for a split that only sets the exploration rows apart, of its exploration mask
    (``mask_sha256``)."""
    return {mask_digest(labels), mask_sha256(labels == EXPLORATION)}
