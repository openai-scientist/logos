"""What a researcher adds by typing it: a hypothesis, a rival, an approach or an objection.

Code reads the words, not a model. A line that begins with a fixed prefix, in English or
Vietnamese (``hypothesis:``, ``giả thuyết:``), is an addition of that kind; the match ignores
case, accents and spacing. ``read`` returns the additions found in some words; ``entries`` turns
the additions in the stage's typed words and review notes into ledger lines by the researcher,
the quote kept verbatim.

Where the words land:
- an objection is an open question for the stage that holds it (a review note also opens a
  request, ``harness.requests``);
- a hypothesis, a rival or an approach typed in a stage that does not own it is an open question
  for the stage that does (``OWNERS``), carried by the ledger;
- S2/S4: once the Lock exists a hypothesis or a rival never joins the confirmatory set; it is
  recorded as an exploratory one and the stage that owns confirmation never reads it."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterable
from datetime import UTC, datetime
from typing import Any, NamedTuple

from logos_contract.handoff_decisions import LedgerEntry

from logos_engine.harness import Workspace
from logos_engine.harness.contract import Actor
from logos_engine.harness.stage_review import RESEARCHER_NOTES
from logos_engine.typed_words import plain as _plain

__all__ = [
    "EXPLORATORY",
    "KINDS",
    "OWNERS",
    "Addition",
    "after_lock",
    "entries",
    "keep_unplaced",
    "read",
    "words",
]

HYPOTHESIS, RIVAL, APPROACH, OBJECTION = "hypothesis", "rival", "approach", "objection"
#: The kind a hypothesis or a rival has after the Lock.
EXPLORATORY = "exploratory_hypothesis"
KINDS = (HYPOTHESIS, RIVAL, APPROACH, OBJECTION)
#: The prefixes of each kind, English then Vietnamese, plain (no accents, lower case).
PREFIXES = {
    HYPOTHESIS: ("hypothesis", "gia thuyet"),
    RIVAL: ("rival", "gia thuyet doi lap", "giai thich khac", "giai thich thay the"),
    APPROACH: ("approach", "cach lam", "phuong phap"),
    OBJECTION: ("objection", "phan doi", "phan bac"),
}
#: The stage that acts on a kind (an objection is acted on where it is made).
OWNERS = {HYPOTHESIS: "hypothesis", RIVAL: "hypothesis", APPROACH: "experiment_design"}
_LOCK = "lock"
#: Where the units of the researcher's words that code could not place are kept.
UNPLACED = "unplaced_words"
#: The line of the review for one of them (the catalog translates it by these words).
UNPLACED_LINE = 'Not placed, kept word for word: "'
UNPLACED_TAIL = '" - if needed, say it again in your note'
_PLAIN_LEADING = re.compile(r"^[\s\-*•>\d.)]*")


class Addition(NamedTuple):
    kind: str
    text: str  # what follows the prefix
    quote: str  # the line as typed, whole


def _match(line: str) -> Addition | None:
    body = _PLAIN_LEADING.sub("", line)
    head, colon, rest = body.partition(":")
    if not colon or not rest.strip():
        return None
    key = " ".join(_plain(head).split())
    for kind, words in PREFIXES.items():
        if key in words:
            return Addition(kind, " ".join(rest.split()), " ".join(line.split()))
    return None


def read(words: str) -> list[Addition]:
    """The additions in ``words``, one per line that begins with a prefix, in order."""
    return [a for line in str(words or "").splitlines() if (a := _match(line)) is not None]


def after_lock(ws: Workspace) -> bool:
    """Whether the Lock exists in this stage's records."""
    return ws.get(_LOCK) is not None


def _digest(text: str) -> str:
    return hashlib.sha256(" ".join(text.split()).casefold().encode()).hexdigest()[:10]


def _typed(ws: Workspace) -> Iterable[tuple[str, str]]:
    for e in ws.decision_entries():
        if e.typed:
            yield e.typed, e.at.date().isoformat()
    for note in (ws.get(RESEARCHER_NOTES) or {}).get("notes") or []:
        yield str(note), ""


def words(ws: Workspace) -> list[str]:
    """Every word the researcher typed in this stage, whole: the answers to its questions, the
    review notes and the units code could not place."""
    kept = [str(u["text"]) for u in (ws.get(UNPLACED) or {}).get("units") or []]
    return [*(text for text, _ in _typed(ws)), *kept]


def _entry(ws: Workspace, a: Addition, at: str) -> LedgerEntry:
    stage = str(getattr(ws.ctx, "engine_key", "") or "")
    kind = EXPLORATORY if a.kind in (HYPOTHESIS, RIVAL) and after_lock(ws) else a.kind
    owner = None if kind == EXPLORATORY else OWNERS.get(a.kind)
    # not acted on here: it waits as a question for the stage that owns it
    waiting = owner is not None and stage != owner
    return LedgerEntry(
        id=f"addition:{kind}:{_digest(a.text)}",
        kind="open_question" if waiting or a.kind == OBJECTION else "words",
        subject=f"addition:{kind}",
        value=a.text,
        source="student",
        state="none" if waiting or a.kind == OBJECTION else "confirmed",
        by="researcher",
        at=at,
        quote=a.quote,
        stage=stage,
    )


def keep_unplaced(ws: Workspace, units: Iterable[str]) -> list[str]:
    """Keep each unit of the researcher's words that code could not place, verbatim, once; the
    units kept now. ``entries`` carries them to the ledger as open questions."""
    held = [dict(u) for u in (ws.get(UNPLACED) or {}).get("units") or []]
    known = {u["text"] for u in held}
    now = datetime.now(UTC).date().isoformat()
    fresh = [t for t in dict.fromkeys(" ".join(u.split()) for u in units) if t and t not in known]
    if fresh:
        ws.put(UNPLACED, {"units": [*held, *({"text": t, "at": now} for t in fresh)]}, Actor.code)
    return fresh


def entries(ws: Workspace) -> list[LedgerEntry]:
    """The ledger lines for every addition the researcher typed in this stage, once each, and
    for each unit of their words that was not placed."""
    found: dict[str, Any] = {}
    for words, at in _typed(ws):
        for a in read(words):
            e = _entry(ws, a, at)
            found.setdefault(e.id, e)
    stage = str(getattr(ws.ctx, "engine_key", "") or "")
    for unit in (ws.get(UNPLACED) or {}).get("units") or []:
        e = LedgerEntry(
            id=f"addition:unplaced:{_digest(unit['text'])}",
            kind="open_question",
            subject="addition:unplaced",
            value=unit["text"],
            source="student",
            state="none",
            by="researcher",
            at=unit["at"],
            quote=unit["text"],
            stage=stage,
        )
        found.setdefault(e.id, e)
    return list(found.values())
