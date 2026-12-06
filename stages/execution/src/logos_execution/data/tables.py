"""The tables of the run: the primary table as the runner reads and cleans it, the validation
table as it is, and the part of the split each primary row belongs to."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from logos_contract import DatasetSnapshot, TableRecipe
from logos_tables.masks import as_missing
from logos_tables.ops import cleaned, stored
from logos_tables.reading import read_dataset
from logos_tables.recipe import kept_words
from logos_tables.split import (
    CONFIRMATION,
    EXPLORATION,
    PART_NAMES,
    RESERVE,
    snapshot_labels,
    snapshot_unit,
)

from logos_execution.data.subgroups import declare_unit_column

#: The keys of a data check that the cleaning steps read.
_CHECK_KEYS = ("id", "kind", "columns", "params", "source_mark")
_PART_CODES = {"exploration": EXPLORATION, "confirmation": CONFIRMATION, "reserve": RESERVE}


def primary_source(snapshot: DatasetSnapshot) -> dict[str, Any]:
    """The snapshot's entry of its primary source."""
    wanted = snapshot.source_roles.get("primary")
    for source in snapshot.sources:
        if source.get("id") == wanted or (wanted is None and source.get("role") == "primary"):
            return source
    raise ValueError("the snapshot names no primary source")


def column_facts(snapshot: DatasetSnapshot) -> list[dict[str, Any]]:
    """What the dataset stage found about columns, each with ``kind``, ``columns`` and ``text``."""
    return [
        {"id": f.id, "kind": f.check_id, "columns": list(f.columns), "text": f.text}
        for f in snapshot.findings
    ]


def cleaning_recipe(snapshot: DatasetSnapshot) -> TableRecipe | None:
    """The snapshot's cleaning recipe with the checks its steps cite; None when it has no step."""
    steps = list(snapshot.cleaning_recipe.get("steps") or [])
    if not steps:
        return None
    checks = [
        {k: c[k] for k in _CHECK_KEYS if k in c} for c in snapshot.data_checks if "origin" in c
    ]
    return TableRecipe(steps=steps, checks=checks)


def load_primary(path: Path, filename: str, snapshot: DatasetSnapshot) -> pd.DataFrame:
    """The primary table: the file as stored, empty cells and NA tokens missing, then the
    snapshot's cleaning recipe. This is the table the runner answers table jobs over."""
    recipe = cleaning_recipe(snapshot)
    kept = kept_words(recipe.steps) if recipe is not None else None
    frame = as_missing(stored(read_dataset(path, filename).frame), kept)
    return frame if recipe is None else cleaned(frame, recipe)


def load_validation(path: Path, filename: str) -> pd.DataFrame:
    """The validation table: as the primary table, without a cleaning recipe."""
    return as_missing(stored(read_dataset(path, filename).frame))


def split_unit(snapshot: DatasetSnapshot) -> str | None:
    """The column whose units the snapshot's split kept whole; None for a split by row, which is
    what a snapshot without the key has."""
    return snapshot_unit(snapshot.split)


def part_labels(frame: pd.DataFrame, snapshot: DatasetSnapshot) -> np.ndarray:
    """The part (exploration, confirmation or reserve) of every row of the primary table. A split
    by unit draws once per unit of its column; ``frame`` must hold that column.

    The column whose units the analyses cluster by is the snapshot's ``analysis_unit``, declared
    on the frame whether or not the split used it; a snapshot without the key leaves the column of
    the split, or the one the table's names suggest."""
    sha256 = str(primary_source(snapshot)["sha256"])
    labels = snapshot_labels(frame, snapshot.split, sha256)
    if (unit := split_unit(snapshot)) is not None:
        declare_unit_column(frame, unit)
    if "analysis_unit" in snapshot.split:
        analysed = snapshot.split["analysis_unit"] or None
        if analysed is not None and analysed not in frame.columns:
            raise ValueError(f"the analysis unit is {analysed}, a column the primary table lacks")
        declare_unit_column(frame, analysed)
    return labels


def part_rows(labels: np.ndarray, part: str) -> np.ndarray:
    """The rows of one part by name; ``all`` keeps every row."""
    if part == "all":
        return np.ones(len(labels), dtype=bool)
    if part not in _PART_CODES:
        raise ValueError(f"unknown part {part!r}; the parts are {', '.join(PART_NAMES.values())}")
    return labels == _PART_CODES[part]


def locked_rows(labels: np.ndarray, program: Any) -> np.ndarray:
    """The rows a locked program reads after the lock: every row when the plan chose every row
    (the program's ``rows`` is ``all``), else the confirmation part. The second computation reads
    the same rows from the same field, so both computations see one population."""
    return part_rows(labels, "all" if getattr(program, "rows", None) == "all" else "confirmation")
