"""What the tried ledger says about the exploration: which entries are surprising, which
have a decision, and whether the exploration must stop."""

from __future__ import annotations

from typing import Any

from logos_engine.harness import Workspace

from logos_execution.data.subgroups import LINEAR_FAMILIES
from logos_execution.workspace import limits_of, listing, mapping, plan_of


def surprising(ledger: list[dict[str, Any]]) -> list[int]:
    """The ``index`` of each entry whose signal passed its noise bar."""
    return [e["index"] for e in ledger if e.get("surprise")]


def decided(ws: Workspace) -> set[int]:
    """The ledger entries that have a candidate card or a reason for setting them aside."""
    found = mapping(ws, "candidates")
    return {c["ledger_index"] for c in found.get("cards", [])} | {
        a["ledger_index"] for a in found.get("set_aside", [])
    }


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
