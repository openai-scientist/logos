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
from logos_engine.i18n import add_words
from logos_engine.typed_words import intent_of

KEY = "study_intent"

_HEAD = "Intent: your words say this analysis is "
_SO = ", so the hypotheses are handed on as "
_WROTE = ' (you wrote: "'
_TAIL = '"). To change it, say so in your note at this review.'
#: The line of what the stage decided; ``{intent}`` is the researcher's word as the set carries it.
DECIDED = f"{_HEAD}{{intent}}{_SO}{{intent}}{_WROTE}{{quote}}{_TAIL}"

_INTENT_VI = {
    "confirmatory": "phân tích xác nhận",
    "exploratory": "phân tích khám phá",
    "descriptive": "phân tích mô tả",
}


def _said_vi(m: re.Match[str]) -> str:
    first, second = (_INTENT_VI.get(m[n], m[n]) for n in (2, 3))
    return (
        f'{m[1]}Mục đích: lời bạn nói cho biết đây là {first}, nên các giả thuyết được chuyển '
        f'tiếp là {second} (bạn viết: "{m[4]}"). Muốn đổi, hãy nói trong ghi chú ở bước duyệt này.'
    )


add_words(
    "vi",
    anchored=[
        (
            re.compile(
                rf"^((?:- )?){re.escape(_HEAD)}(\w+){re.escape(_SO)}(\w+){re.escape(_WROTE)}"
                rf"(.*?){re.escape(_TAIL)}$",
                re.M | re.S,
            ),
            _said_vi,
        )
    ],
)


def stated(ws: Workspace) -> str | None:
    """The intent the researcher's words state: the one all their statements agree on."""
    found = {
        said
        for text in researcher_additions.words(ws)
        if (said := intent_of(text)) is not None
    }
    return next(iter(found)) if len(found) == 1 else None


_PIECE = re.compile(r"(?<=[.;!?])\s+|\n")
_MARKER = re.compile(r"^\W*(?:\d{1,2}|[A-Za-z])?\W*$")


def took(ws: Workspace, unit: str) -> str:
    """Read the intent in a unit of words code could not place, as soon as it is read: the
    decided line is written now, and the pieces of the unit that state it are taken from it. The
    rest of the unit is returned; the whole unit when the words state no one intent."""
    pieces = [p for p in _PIECE.split(unit) if p.strip()]
    said = [p for p in pieces if intent_of(p) is not None]
    if not said or note(ws) is None or {intent_of(p) for p in said} != {stated(ws)}:
        return unit
    rest = " ".join(p for p in pieces if p not in said)
    return "" if _MARKER.match(rest) else rest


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
