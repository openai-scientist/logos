"""The time a group may take, as data, and the report of the groups that miss it."""

from __future__ import annotations

from typing import Any

GRID_ROWS = (1_000, 10_000, 50_000, 200_000)
GRID_COLUMNS = (20, 170)

#: Seconds a group may take at 170 columns, by rows (a table is held to the first size that holds
#: its rows). The groups of one table add up to the share of the code in the owner's limit: about
#: 3 minutes at 50,000 rows by 170 columns, so that with the model's description (2 min), the repair
#: agents (4 min) and the hand-over (1 min) the stage ends in about 10 minutes, without the
#: researcher's time. A screening check is not a group here: with the checks side by side the time
#: of one check includes waiting for the others, so only the screening as a whole is held.
TARGET_SECONDS: dict[str, dict[int, float]] = {
    "read": {1_000: 2, 10_000: 3, 50_000: 5},
    "profile": {1_000: 6, 10_000: 8, 50_000: 15},
    "as_missing": {1_000: 3, 10_000: 4, 50_000: 8},
    "quality_keys_hash": {1_000: 2, 10_000: 8, 50_000: 20},
    "missingness": {1_000: 8, 10_000: 15, 50_000: 45},
    "text_variants": {1_000: 1, 10_000: 3, 50_000: 6},
    "screening": {1_000: 20, 10_000: 45, 50_000: 80},
}
NARROW_SHARE = 0.25
#: Rows beyond the last target are told in advance as: seconds of the last target times the ratio of
#: the rows (cost grows at most linearly in the rows).
EXTRAPOLATE = True


def target(group: str, rows: int, columns: int) -> float | None:
    """The seconds ``group`` may take on a table of this size; None when no target is set."""
    steps = TARGET_SECONDS.get(group)
    if not steps:
        return None
    known = sorted(steps)
    base = next((steps[r] for r in known if rows <= r), None)
    if base is None:
        base = steps[known[-1]] * rows / known[-1]
    return base if columns >= 100 else base * NARROW_SHARE


def over_target(cells: list[dict[str, Any]]) -> list[str]:
    """One line per group that took longer than its target."""
    lines = []
    for cell in cells:
        for g in cell["groups"]:
            limit = target(g["group"], cell["rows"], cell["columns"])
            if limit is not None and g["seconds"] > limit:
                size = f"{cell['rows']}x{cell['columns']}"
                lines.append(f"{size} {g['group']}: {g['seconds']} s > {limit:.1f} s")
    return lines
