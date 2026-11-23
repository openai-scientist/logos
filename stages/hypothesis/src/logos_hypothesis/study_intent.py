"""What the researcher said the analysis is for: confirmatory, exploratory or descriptive.

Code reads the words they typed (``logos_engine.typed_words.intent_of``), never a model. A
statement that code cannot read, that two phrases contradict or that is turned around ("this is
not exploratory") sets nothing, and the hypotheses keep the intent they have without a statement.
The intent is carried on each hypothesis of the set (``HypothesisEntry.intent``) and shown among
what the stage decided."""

from __future__ import annotations

import re

from logos_engine import researcher_additions
from logos_engine.harness import Actor, Workspace
from logos_engine.typed_words import intent_of

KEY = "study_intent"

#: The line of what the stage decided; ``{intent}`` is the researcher's word as the set carries it.
DECIDED = (
    "Intent: your words say this analysis is {intent}, so the hypotheses are handed on as "
    '{intent} (you wrote: "{quote}"). To change it, say so in your note at this review.'
)


def stated(ws: Workspace) -> str | None:
    """The intent the researcher's words state: the one all their statements agree on."""
    found = {
        said
        for text in researcher_additions.words(ws)
        if (said := intent_of(text)) is not None
    }
    return next(iter(found)) if len(found) == 1 else None


def note(ws: Workspace) -> str | None:
    """Keep the stated intent and say so once among what the stage decided; the intent, or None
    when the researcher stated none."""
    intent = stated(ws)
    if intent is None:
        return None
    quote = next(
        " ".join(unit.split())
        for text in researcher_additions.words(ws)
        for unit in re.split(r"[\n.;!?]+", text)
        if intent_of(unit) == intent
    )
    if (ws.get(KEY) or {}).get("intent") != intent:
        ws.put(KEY, {"intent": intent, "quote": quote}, Actor.code)
        ws.note_decided(DECIDED.format(intent=intent, quote=quote[:200]))
    return intent
