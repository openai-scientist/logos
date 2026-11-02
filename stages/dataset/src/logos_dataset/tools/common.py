"""What several tools and guards share."""

from __future__ import annotations

from typing import Any

from logos_engine.harness import Workspace
from logos_tables.checks import DataCheck

from logos_dataset.workspace import dictionary_of, put


def refuse(reason: str) -> dict[str, Any]:
    """The result of a tool call that changed nothing; the agent reads the reason and fixes it."""
    return {"error": reason}


def refusal_of(entry: str, reason: str) -> dict[str, Any]:
    """One refused entry of a batch call: which entry, why, and what to do."""
    return {"entry": entry, "error": reason, "next": "correct this entry and send it again"}


def batch_outcome(accepted: list[dict[str, Any]], refused: list[dict[str, Any]]) -> dict[str, Any]:
    """The result of a batch call: what was stored and, for each refused entry, its reason. A
    call that stored nothing is an error that names every reason."""
    if refused and not accepted:
        reasons = "; ".join(f"{r['entry']}: {r['error']}" for r in refused)
        return {**refuse(reasons), "accepted": [], "refused": refused}
    return {"ok": True, "accepted": accepted, "refused": refused}


def has_codebook(ws: Workspace) -> bool:
    return bool(((ws.get("data_card") or {}).get("source") or {}).get("codebook"))


def cut_columns(ws: Workspace) -> set[str]:
    """Columns whose invalid values the recipe sets to missing."""
    steps = (ws.get("cleaning_recipe") or {}).get("steps", [])
    return {s["column"] for s in steps if s["kind"] == "set_invalid_missing"}


def unknown_columns(ws: Workspace, columns: list[str]) -> list[str]:
    known = {r["column"] for r in dictionary_of(ws)}
    return [c for c in columns if c not in known]


def small_counts_hidden(values: dict[str, Any], min_cell: int) -> dict[str, Any]:
    """Counts for the agent: a count between 1 and ``min_cell - 1`` is not shown."""
    return {
        k: None if isinstance(v, int) and not isinstance(v, bool) and 0 < v < min_cell else v
        for k, v in values.items()
    }


def check_entry(check: DataCheck, origin: str) -> dict[str, Any]:
    return {**check.model_dump(mode="json"), "origin": origin}


__all__ = [
    "batch_outcome",
    "check_entry",
    "cut_columns",
    "has_codebook",
    "put",
    "refusal_of",
    "refuse",
    "small_counts_hidden",
    "unknown_columns",
]
