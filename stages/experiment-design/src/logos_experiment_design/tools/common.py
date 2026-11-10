"""What several tools share."""

from __future__ import annotations

from typing import Any

from logos_engine.harness import Workspace

from logos_experiment_design.workspace import hypotheses_of, hypothesis_of


def refuse(reason: str) -> dict[str, Any]:
    """The result of a tool call that changed nothing; the agent reads the reason and fixes it."""
    return {"error": reason}


def unknown_hypothesis(ws: Workspace, hid: str) -> str | None:
    if hypothesis_of(ws, hid) is None:
        known = ", ".join(h["id"] for h in hypotheses_of(ws))
        return f"{hid} is not a hypothesis of the set; the hypotheses are {known}"
    return None


def first(problems: list[str], shown: int = 4) -> str:
    more = f"; and {len(problems) - shown} more" if len(problems) > shown else ""
    return "; ".join(problems[:shown]) + more
