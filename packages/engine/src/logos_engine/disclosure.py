"""The S3 check on what a stage publishes: no JSON artifact carries a count that is a small cell.

A count between 1 and ``min_cell - 1`` (under the key ``count`` or ``n``) lets a reader pick out
individual rows, so no artifact of any stage may carry one; the stage suppresses such counts when
it builds the artifact, and this is the last check before the file leaves the engine
(``Runner._upload``). The rule is the one the runner firewall and the tables package apply to a
result (``logos_tables.quality.disclosure_violations``); the engine keeps its own copy because it
imports neither.
"""

from __future__ import annotations

import json
from typing import Any

#: The smallest count a published file may show, when the stage's settings name none (the default
#: of ``min_cell`` in the run options of the contract).
DEFAULT_MIN_CELL = 5
_SIZE_KEYS = ("count", "n")
#: Units that say a count is not a number of rows: an object with ``unit`` of one of these, or a
#: figure whose ``y.unit`` is one, counts something else (the permutations of a null), so its
#: counts name no row. A count with no such unit stays checked. Kept in step with
#: ``logos_tables.quality.NON_ROW_UNITS``.
NON_ROW_UNITS = frozenset({"permutations"})


def small_cells(obj: Any, min_cell: int) -> list[str]:
    """Paths of every integer under a key ``count`` or ``n`` between 1 and ``min_cell - 1``,
    outside an object that declares a non-row unit. Kept in step with
    ``logos_tables.quality.disclosure_violations``."""
    paths: list[str] = []

    def walk(node: Any, path: str) -> None:
        if isinstance(node, dict):
            if node.get("unit") in NON_ROW_UNITS:
                return
            y = node.get("y")
            figure_not_rows = isinstance(y, dict) and y.get("unit") in NON_ROW_UNITS
            for key, value in node.items():
                if figure_not_rows and key == "rows":
                    continue
                here = f"{path}.{key}" if path else str(key)
                if (
                    key in _SIZE_KEYS
                    and isinstance(value, int)
                    and not isinstance(value, bool)
                    and 0 < value < min_cell
                ):
                    paths.append(here)
                else:
                    walk(value, here)
        elif isinstance(node, list | tuple):
            for i, value in enumerate(node):
                walk(value, f"{path}[{i}]")

    walk(obj, "")
    return paths


def disclosure_problem(data: bytes, media_type: str, min_cell: int) -> str | None:
    """Why the bytes of an artifact may not be published, or ``None``. Only JSON is read: a file
    of any other type holds no count a reader could pick out by key."""
    if media_type != "application/json":
        return None
    try:
        found = small_cells(json.loads(data), min_cell)
    except ValueError:
        return None
    if not found:
        return None
    shown = ", ".join(found[:5]) + (f" and {len(found) - 5} more" if len(found) > 5 else "")
    return f"counts below {min_cell} appear at: {shown}"
