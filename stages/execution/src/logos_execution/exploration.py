"""What the tried ledger says about the exploration: which entries are surprising, which
have a decision, and whether the exploration must stop."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from logos_engine.harness import Workspace

from logos_execution.data.subgroups import LINEAR_FAMILIES, unit_column
from logos_execution.workspace import limits_of, listing, mapping, plan_of


def crossing_gap(frame: pd.DataFrame, labels: np.ndarray) -> str | None:
    """A sentence that says how many units have rows in more than one part, or None when the
    table has no repeated unit or no unit crosses. The split is by row, so such units make the
    parts dependent: a finding of one part is then not tested on fully separate data."""
    column = unit_column(frame)
    if column is None:
        return None
    parts = pd.Series(labels).groupby(frame[column].to_numpy()).nunique()
    crossing = int((parts > 1).sum())
    if crossing == 0:
        return None
    return (
        f"{crossing} of {len(parts)} units of {column} have rows in more than one part: "
        "the exploration and the confirmation rows are not fully separate"
    )


def surprising(ledger: list[dict[str, Any]]) -> list[int]:
    """The ``index`` of each entry whose signal passed its noise bar."""
    return [e["index"] for e in ledger if e.get("surprise")]


def decided(ws: Workspace) -> set[int]:
    """The ledger entries that have a candidate card or a reason for setting them aside."""
    found = mapping(ws, "candidates")
    return {
        c["ledger_index"] for c in found.get("cards", []) if c.get("ledger_index") is not None
    } | {a["ledger_index"] for a in found.get("set_aside", [])}


def streak(ledger: list[dict[str, Any]]) -> int:
    """The procedures at the end of the ledger in a row that stayed under their noise bar."""
    count = 0
    for entry in reversed(ledger):
        if entry.get("surprise"):
            break
        count += 1
    return count


def scannable(ws: Workspace) -> list[str]:
    """The hypotheses whose main program the subgroup scan accepts, in plan order."""
    families = {f.value for f in LINEAR_FAMILIES}
    return [h["id"] for h in plan_of(ws).hypotheses if h["program"].get("family") in families]


def unscanned(ws: Workspace) -> list[str]:
    """The scannable hypotheses that no procedure of the ledger has scanned yet."""
    done = {e["arguments"]["hypothesis_id"] for e in listing(ws, "ledger")}
    return [hid for hid in scannable(ws) if hid not in done]


def stop_reason(ws: Workspace) -> str | None:
    """Why no further procedure is allowed, or None. A streak under the noise bar ends the
    exploration only once every scannable hypothesis has had a procedure."""
    ledger, limits = listing(ws, "ledger"), limits_of(ws)
    if len(ledger) >= limits.explore_max_procedures:
        return f"stop exploring: {len(ledger)} procedures are done, the most the settings allow"
    if streak(ledger) >= limits.explore_noise_streak and not unscanned(ws):
        return (
            f"stop exploring: {limits.explore_noise_streak} procedures in a row stayed under "
            "their noise bar"
        )
    return None
