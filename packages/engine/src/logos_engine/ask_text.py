"""The text of an ask: a short prompt that goes to the researcher, and the background that stays
with the record. Code that builds a question puts the reasons (why it matters, the risk, what
approving does) after ``BACKGROUND``; the run shows the part before it and keeps the whole text in
the ask's event, its stored question and the gate's record, so nothing is lost and the ask goes
straight to the decision."""

import re
from collections.abc import Collection, Iterable
from typing import Any

from logos_contract.language import NAMES, detect_language, numbers

#: The line that ends the part of a question the researcher is shown.
BACKGROUND = "[background]"
#: The longest prompt, in characters, that a gate shows.
ASK_MAX_CHARS = 800
#: The mark that says the decision is the researcher's alone (a lock, a final claim, a value of
#: the data, a fact only they know); code adds it, never a model.
YOURS_TAG = "(your decision)"
#: The line that points to the report of the stage when a prompt was cut.
IN_REPORT = "The rest is in the report of this stage."
#: The room an agent's question leaves for the mark of a decision and the pointer to the report.
AGENT_TEXT_ROOM = 120
_REF = re.compile(r"\{\{ref:[^}]*\}\}")


#: How a typed question opens, in the languages of the gates (lower case, accents kept): a typed
#: answer that opens with one of these, or ends with a question mark, is a question to the agent.
_QUESTION_OPENERS = (
    "sao",
    "vì sao",
    "tại sao",
    "thế nào",
    "như thế nào",
    "có nên",
    "có phải",
    "là gì",
    "nghĩa là gì",
    "bao nhiêu",
    "why",
    "how",
    "what",
    "which",
    "should",
    "does",
    "is it",
    "can ",
)


def asks_more(typed: str) -> bool:
    """Whether the text a researcher typed at a gate is a question to the agent rather than an
    answer to the decision: it ends with a question mark or opens with a question word."""
    said = " ".join(typed.lower().split())
    if not said:
        return False
    if said.endswith(("?", "？")):
        return True
    return any(said == w.strip() or said.startswith(w.strip() + " ") for w in _QUESTION_OPENERS)


def with_background(body: str, background: str) -> str:
    """``body`` for the researcher, and ``background`` kept beside it."""
    background = background.strip()
    return f"{body}\n\n{BACKGROUND}\n{background}" if background else body


def split_background(question: str) -> tuple[str, str]:
    """``(shown, background)`` of a question built with ``with_background``; a question with no
    background is all shown."""
    shown, found, background = question.partition(f"\n\n{BACKGROUND}\n")
    return (shown, background) if found else (question, "")


#: The least room, in characters, a line of a cut prompt keeps while every line stays.
_LEAST_LINE = 30


def _shares(sizes: list[int], room: int, least: int) -> list[int] | None:
    """The room each line of a prompt gets when all of them must stay: a line that fits an equal
    share keeps its length, and what it leaves goes to the longer lines. None when the lines are
    too many for ``least`` characters each (the newlines count one each)."""
    lines = len(sizes)
    room -= lines - 1
    if room < least * sum(1 for s in sizes if s):
        return None
    shares = [0] * lines
    open_ = list(range(lines))
    while open_:
        fair = room // len(open_)
        short = [i for i in open_ if sizes[i] <= fair]
        if not short:
            for i in open_:
                shares[i] = fair
            break
        for i in short:
            shares[i] = sizes[i]
            room -= sizes[i]
        open_ = [i for i in open_ if i not in short]
    return shares


def capped(prompt: str, limit: int, pointer: str) -> str:
    """``prompt`` cut to fit ``limit`` characters with ``pointer`` as its last line. Every line
    stays, the decision first, each shortened at a word to its share of the room; only when the
    lines are too many for that does a later line drop, and a header (a line ending in a colon)
    never ends the text with none of its items. A prompt within the limit is unchanged."""
    if len(prompt) <= limit:
        return prompt
    room = limit - len(pointer) - 2

    def fit(line: str, space: int) -> str:
        if len(line) <= space:
            return line
        return line[: max(space, 3) - 3].rsplit(" ", 1)[0].rstrip(",;:") + "..."

    first, *rest = prompt.split("\n")
    shares = _shares([len(first), *map(len, rest)], room, _LEAST_LINE)
    if shares is not None:
        # every line stays: a line within its share is whole, the longer ones are shortened at a
        # word, so a line late in the prompt (a proposal, a hint on how to answer) is not lost
        kept = [fit(line, s) for line, s in zip([first, *rest], shares, strict=True)]
        return "\n".join(kept).rstrip() + f"\n\n{pointer}"
    kept = [fit(first, room)]
    used = len(kept[0])
    for line in rest:
        space = room - used - 1
        if space < 20:
            break
        kept.append(fit(line, space))
        used += len(kept[-1]) + 1
    while len(kept) > 1 and kept[-1].rstrip().endswith(":"):
        kept.pop()
    return "\n".join(kept).rstrip() + f"\n\n{pointer}"


_CITE = re.compile(r"\{\{cite:([^}]*)\}\}")
_KNOWLEDGE = re.compile(r"\{\{knowledge:([^}]*)\}\}")
_SENTENCE = re.compile(r"(?<=[.!?;])\s+|\n+")


def cited_ids(said: str) -> list[str]:
    """The ids of every ``{{cite:<id>}}`` of ``said``, in order."""
    return [i.strip() for i in _CITE.findall(said)]


def show_marks(said: str) -> str:
    """``said`` as the researcher reads it: a ``{{cite:<id>}}`` as ``[source: <id>]`` and a
    ``{{knowledge:<words>}}`` as a statement from general knowledge, not a result of the study."""
    said = _CITE.sub(lambda m: f"[source: {m.group(1).strip()}]", said)
    return _KNOWLEDGE.sub(lambda m: f"(general knowledge, not a result here: {m.group(1)})", said)


def new_numbers(said: str, *held: str, cite_ids: Collection[str] = ()) -> list[str]:
    """The numbers of ``said`` that no text of ``held`` has, sorted. A number the agent writes
    is one the question or the workspace holds, or sits inside a ``{{ref:...}}`` (a value of the
    study), or inside a ``{{knowledge:...}}`` (an assumption from general knowledge), or in a
    sentence that carries a ``{{cite:<id>}}`` of ``cite_ids`` (a source of the run). S1: the
    agent produces no research result."""
    allowed = set(numbers(*held))
    said = _KNOWLEDGE.sub(" ", said)
    kept = [s for s in _SENTENCE.split(said) if not set(cited_ids(s)) & set(cite_ids)]
    return sorted(set(numbers(_REF.sub(" ", _CITE.sub(" ", "\n".join(kept))))) - allowed)


def citable_ids(ws: Any) -> set[str]:
    """The ids a ``{{cite}}`` may name in a run: the cards and the literature records the
    workspace holds."""
    found: set[str] = set()
    for key, field in (("cards", "card_id"), ("records", "record_id")):
        found |= {str(x[field]) for x in ws.get(key) or [] if isinstance(x, dict) and x.get(field)}
    return found


def agent_text_problems(
    texts: Iterable[str],
    held: Iterable[str],
    *,
    shown: str = "",
    language: str | None = None,
    cite_ids: Collection[str] = (),
) -> list[str]:
    """What is wrong with the words an agent wrote for the researcher; empty when they may go.

    The one gate of student-facing text the agent wrote: every number is one of ``held`` (the
    workspace or the question's own data), sits inside a ``{{ref:...}}`` or a
    ``{{knowledge:...}}``, or stands in a sentence with a ``{{cite:<id>}}`` whose id is in
    ``cite_ids``; a cite of an id that is none of them is refused; the part the researcher is
    shown (``shown``, the prompt before its background) fits a gate; and, when ``language`` is
    given because nothing translates the words, they are written in it."""
    said = list(texts)
    found: list[str] = []
    if unknown := sorted({i for s in said for i in cited_ids(s)} - set(cite_ids)):
        found.append(f"{unknown} are no card or record of the run: cite only an id the run holds")
    if added := new_numbers("\n".join(said), *held, cite_ids=cite_ids):
        found.append(
            f"numbers {added} are not values of the study: say it in words, point to a "
            "value of the workspace, cite a source of the run, or mark it as general knowledge"
        )
    room = ASK_MAX_CHARS - AGENT_TEXT_ROOM
    if len(shown) > room:
        found.append(f"the question has {len(shown)} characters; write at most {room}")
    written = detect_language("\n".join(said))
    if language in NAMES and written is not None and written != language:
        found.append(f"write the question in {NAMES[language]}, the researcher's language")
    return found
