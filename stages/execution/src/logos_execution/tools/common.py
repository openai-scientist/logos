"""What several tools share."""

from __future__ import annotations

import re
from typing import Any

from logos_contract.language import NAMES, detect_language
from logos_engine.harness import Workspace, prose_numbers

from logos_execution import programs, tree
from logos_execution.workspace import plan_of, sealed, snapshot_of

_ROUND = re.compile(r"\bR\d+\b")
SEALED = "results are sealed until request_unseal succeeds"


def refuse(reason: str) -> dict[str, Any]:
    """The result of a tool call that changed nothing; the agent reads the reason and acts on it."""
    return {"error": reason}


def number_refusal(ws: Workspace, text: str) -> str | None:
    """The reason a free text of the agent is refused: it holds a number that is not part of an
    identifier (a hypothesis or an experiment id such as H1 or H1-fork-1, a node of the research
    tree such as n01, a round such as R1, a column of the dictionary such as G3) and that the
    researcher did not type. An identifier names an object; it is not a result. Every other number
    must come from code."""
    plan = plan_of(ws)
    found = {h["id"] for h in plan.hypotheses} | {s.entry_id for s in programs.slots(plan)}
    found |= {n["node_id"] for n in tree.state(ws)["nodes"]}
    found |= {str(r["column"]) for r in snapshot_of(ws).dictionary if r.get("column")}
    checked = prose_numbers(_ROUND.sub(" ", text), found, ws.researcher_words(with_approved=True))
    if checked.ok:
        return None
    return f"{checked.reason}; numbers come from code, so only a plan identifier such as H1 has one"


def words_refusal(ws: Workspace, text: str) -> str | None:
    """The reason the words an agent wrote for the researcher are refused: a number that is not a
    plan identifier or a ``{{ref:...}}`` mark (S1), or words in another language than the run's
    (nothing translates them)."""
    if reason := number_refusal(ws, text):
        return reason
    language = ws.ctx.language
    written = detect_language(text)
    if language in NAMES and written is not None and written != language:
        return f"write it in {NAMES[language]}, the researcher's language"
    return None


def sealed_refusal(ws: Workspace) -> str | None:
    return SEALED if sealed(ws) else None
