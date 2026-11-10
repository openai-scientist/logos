"""The wording of a finding about the groups of a sensitive column: a subgroup candidate on a
column the data stage marked as sensitive carries a fixed line, and the package flags it."""

from __future__ import annotations

from typing import Any

from logos_engine.harness import Workspace

from logos_execution.workspace import snapshot_of

FRAMING = (
    "an observed difference between groups, not a property of the group; "
    "it can come from structural causes"
)
FLAG = "sensitive_group"


def framing_fields(ws: Workspace, column: str) -> dict[str, Any]:
    """The fields a candidate card on ``column`` carries: none for an unmarked column."""
    kind = snapshot_of(ws).sensitive_columns.get(column)
    return {"sensitive": kind, "framing": FRAMING} if kind else {}
