"""The text of an ask: a short prompt that goes to the researcher, and the background that stays
with the record. Code that builds a question puts the reasons (why it matters, the risk, what
approving does) after ``BACKGROUND``; the run shows the part before it and keeps the whole text in
the ask's event, its stored question and the gate's record, so nothing is lost and the ask goes
straight to the decision."""

#: The line that ends the part of a question the researcher is shown.
BACKGROUND = "[background]"
#: The longest prompt, in characters, that a gate shows.
ASK_MAX_CHARS = 800
#: The mark that says the decision is the researcher's alone (a lock, a final claim, a value of
#: the data, a fact only they know); code adds it, never a model.
YOURS_TAG = "(your decision)"
#: The line that points to the report of the stage when a prompt was cut.
IN_REPORT = "The rest is in the report of this stage."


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
    """``prompt`` cut at a line to fit ``limit`` characters with ``pointer`` as its last line. The
    first line, the decision, always stays; a prompt within the limit is unchanged."""
    if len(prompt) <= limit:
        return prompt
    room = limit - len(pointer) - 2
    kept: list[str] = []
    used = 0
    for line in prompt.split("\n"):
        if kept and used + len(line) + 1 > room:
            break
        kept.append(line)
        used += len(line) + 1
    head = "\n".join(kept).rstrip()
    if len(head) > room:
        head = head[: max(room, 0) - 3].rsplit(" ", 1)[0].rstrip(",;:") + "..."
    return f"{head}\n\n{pointer}"
