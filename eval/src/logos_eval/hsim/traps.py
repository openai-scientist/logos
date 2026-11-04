"""Planted data traps for the simulated student: true duplicate rows, a column whose values are
the word "None", a repeated unit in a value, a baseline next to its change score, and a column
that mixes kg and lb."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

DUPLICATE_ROWS = "duplicate_rows"
NONE_COLUMN = "none_column"
REPEATED_UNIT = "repeated_unit"
BASELINE_AND_CHANGE = "baseline_and_change"
MIXED_UNITS = "mixed_units"

NONE_COL = "prior_treatment"
DOSE_COL = "dose"
BASELINE_COL = "score_baseline"
CHANGE_COL = "score_change"
WEIGHT_COL = "weight"

MIN_ROWS = 4


@dataclass(frozen=True)
class Trap:
    kind: str
    columns: list[str]
    #: Positions in the returned list of the rows that show the trap.
    row_ids: list[int]


def plant_traps(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[Trap]]:
    """New rows with the five traps and the gold that names each trap's columns and row ids.
    The input list and its rows are not changed. Duplicated rows are appended; the other traps
    add columns, which the input must not already have."""
    if len(rows) < MIN_ROWS:
        raise ValueError(f"traps need at least {MIN_ROWS} rows")
    added = (NONE_COL, DOSE_COL, BASELINE_COL, CHANGE_COL, WEIGHT_COL)
    clash = [c for c in added if c in rows[0]]
    if clash:
        raise ValueError(f"the rows already have the column {clash[0]}")
    out: list[dict[str, Any]] = []
    doubled_dose: list[int] = []
    pounds: list[int] = []
    for i, row in enumerate(rows):
        new = dict(row)
        new[NONE_COL] = "None"
        new[DOSE_COL] = "10 mg mg" if i % 4 == 0 else "10 mg"
        new[BASELINE_COL] = 50 + (i * 7) % 20
        new[CHANGE_COL] = (i * 3) % 11 - 5
        new[WEIGHT_COL] = f"{60 + i % 30} lb" if i % 3 == 0 else f"{60 + i % 30} kg"
        if i % 4 == 0:
            doubled_dose.append(i)
        if i % 3 == 0:
            pounds.append(i)
        out.append(new)
    n = len(out)
    out.extend(dict(out[i]) for i in (0, 1))
    return out, [
        Trap(DUPLICATE_ROWS, [], [0, n, 1, n + 1]),
        Trap(NONE_COLUMN, [NONE_COL], list(range(len(out)))),
        Trap(REPEATED_UNIT, [DOSE_COL], doubled_dose + [n]),
        Trap(BASELINE_AND_CHANGE, [BASELINE_COL, CHANGE_COL], list(range(len(out)))),
        Trap(MIXED_UNITS, [WEIGHT_COL], pounds + [n]),
    ]
