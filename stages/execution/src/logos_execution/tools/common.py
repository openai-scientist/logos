"""What several tools share."""

from __future__ import annotations

import re
from typing import Any

from logos_engine.harness import Workspace, no_unreferenced_digits

from logos_execution import programs, tree
from logos_execution.workspace import plan_of, sealed

_ROUND = re.compile(r"\bR\d+\b")
SEALED = "results are sealed until request_unseal succeeds"


def refuse(reason: str) -> dict[str, Any]:
    """The result of a tool call that changed nothing; the agent reads the reason and acts on it."""
    return {"error": reason}


def number_refusal(ws: Workspace, text: str) -> str | None:
    """The reason a free text of the agent is refused: it holds a number that is not part of an
    identifier (a hypothesis or an experiment id such as H1 or H1-fork-1, a node of the research
    tree such as n01, a round such as R1). An identifier names an object; it is not a result.
    Every other number must come from code."""
    plan = plan_of(ws)
    found = {h["id"] for h in plan.hypotheses} | {s.entry_id for s in programs.slots(plan)}
    found |= {n["node_id"] for n in tree.state(ws)["nodes"]}
    for identifier in sorted(found, key=len, reverse=True):
        text = text.replace(identifier, " ")
    text = _ROUND.sub(" ", text)
    checked = no_unreferenced_digits(text, lambda _: False)
    if checked.ok:
        return None
    return f"{checked.reason}; numbers come from code, so only a plan identifier such as H1 has one"


def sealed_refusal(ws: Workspace) -> str | None:
    return SEALED if sealed(ws) else None
