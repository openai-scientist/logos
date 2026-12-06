"""The words a researcher typed that code could not place, kept verbatim.

Code never reads a typed line for a kind: the researcher's words are read by the model reading
(``statements.read``) and by the agent through the requests (``harness.requests``). This module
holds only what has a reader: ``keep_unplaced`` keeps each unit of their words the reading could
not place, once, and ``words`` returns every word they typed in the stage (answers, review notes,
the units kept), whole."""

from __future__ import annotations

from collections.abc import Iterable
from datetime import UTC, datetime

from logos_engine.harness import Workspace
from logos_engine.harness.contract import Actor
from logos_engine.harness.stage_review import RESEARCHER_NOTES

__all__ = ["UNPLACED_LINE", "UNPLACED_TAIL", "keep_unplaced", "words"]

#: Where the units of the researcher's words that code could not place are kept.
UNPLACED = "unplaced_words"
#: The line of the review for one of them (the catalog translates it by these words).
UNPLACED_LINE = 'Not placed, kept word for word: "'
UNPLACED_TAIL = '" - if needed, say it again in your note'


def _typed(ws: Workspace) -> Iterable[str]:
    for e in ws.decision_entries():
        if e.typed:
            yield e.typed
    for note in (ws.get(RESEARCHER_NOTES) or {}).get("notes") or []:
        yield str(note)


def words(ws: Workspace) -> list[str]:
    """Every word the researcher typed in this stage, whole: the answers to its questions, the
    review notes and the units code could not place."""
    kept = [str(u["text"]) for u in (ws.get(UNPLACED) or {}).get("units") or []]
    return [*_typed(ws), *kept]


def keep_unplaced(ws: Workspace, units: Iterable[str]) -> list[str]:
    """Keep each unit of the researcher's words that code could not place, verbatim, once; the
    units kept now."""
    held = [dict(u) for u in (ws.get(UNPLACED) or {}).get("units") or []]
    known = {u["text"] for u in held}
    now = datetime.now(UTC).date().isoformat()
    fresh = [t for t in dict.fromkeys(" ".join(u.split()) for u in units) if t and t not in known]
    if fresh:
        ws.put(UNPLACED, {"units": [*held, *({"text": t, "at": now} for t in fresh)]}, Actor.code)
    return fresh
