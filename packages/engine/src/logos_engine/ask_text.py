"""The text of an ask: a short prompt that goes to the researcher, and the background that stays
with the record. Code that builds a question puts the reasons (why it matters, the risk, what
approving does) after ``BACKGROUND``; the run shows the part before it and keeps the whole text in
the ask's event, its stored question and the gate's record, so nothing is lost and the ask goes
straight to the decision."""

import re
from collections.abc import Iterable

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


def capped(prompt: str, limit: int, pointer: str) -> str:
    """``prompt`` cut to fit ``limit`` characters with ``pointer`` as its last line. The first
    line, the decision, always stays. A later line that does not fit is shortened at a word, not
    dropped, while room remains; a header (a line ending in a colon) never ends the text with none
    of its items. A prompt within the limit is unchanged."""
    if len(prompt) <= limit:
        return prompt
    room = limit - len(pointer) - 2

    def fit(line: str, space: int) -> str:
        if len(line) <= space:
            return line
        return line[: max(space, 3) - 3].rsplit(" ", 1)[0].rstrip(",;:") + "..."

    first, *rest = prompt.split("\n")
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


def new_numbers(said: str, *held: str) -> list[str]:
    """The numbers of ``said`` that no text of ``held`` has, outside a ``{{ref:...}}``, sorted.
    A number the agent writes must be one the question or the workspace already holds (S1: the
    agent produces no result)."""
    allowed = set(numbers(*held))
    return sorted(set(numbers(_REF.sub(" ", said))) - allowed)


def agent_text_problems(
    texts: Iterable[str],
    held: Iterable[str],
    *,
    shown: str = "",
    language: str | None = None,
) -> list[str]:
    """What is wrong with the words an agent wrote for the researcher; empty when they may go.

    The one gate of student-facing text the agent wrote: every number is one of ``held`` (the
    workspace or the question's own data) or sits inside a ``{{ref:...}}``; the part the
    researcher is shown (``shown``, the prompt before its background) fits a gate; and, when
    ``language`` is given because nothing translates the words, they are written in it."""
    said = list(texts)
    found: list[str] = []
    if added := new_numbers("\n".join(said), *held):
        found.append(
            f"numbers {added} are not values of the study: say it in words, or point to a "
            "value of the workspace instead of writing the number"
        )
    room = ASK_MAX_CHARS - AGENT_TEXT_ROOM
    if len(shown) > room:
        found.append(f"the question has {len(shown)} characters; write at most {room}")
    written = detect_language("\n".join(said))
    if language in NAMES and written is not None and written != language:
        found.append(f"write the question in {NAMES[language]}, the researcher's language")
    return found
