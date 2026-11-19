"""What the documentation of a source says about how the data came to be. Code names the topics:
how people were recruited, when the data were collected, and how each column of the question is
measured. An agent reads the documents and, for each topic, states one sentence with the tool
``quote_method`` and the exact passage that backs it, or says the documents are silent. Code keeps
a sentence only when the passage stands in a document the run read, holds every number of the
sentence, and, for a scale, names the column. A note is a proposal for the researcher, never a
fact: it removes no limit."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from logos_engine.harness import CheckResult, Workspace
from logos_engine.harness.tool_rules import ToolRule

from logos_dataset import documents
from logos_dataset.workspace import dictionary_of, limits_of, put, question_columns

NOTES = "method_notes"
RECRUITMENT = "recruitment"
PERIOD = "period"
SCALE = "scale:"
MAX_STATEMENT = 240
_NUMBER = re.compile(r"\d+(?:\.\d+)?")


@dataclass
class Call:
    """What ``quote_method`` is asked to check."""

    ws: Workspace
    topic: str
    statement: str
    quote: str
    silent: bool
    min_chars: int


def topics(ws: Workspace) -> list[str]:
    """The topics of the run: two of the source, and the scale of each non-key column of the
    question."""
    keys = {r["column"] for r in dictionary_of(ws) if r.get("role") == "key"}
    scales = [f"{SCALE}{c}" for c in question_columns(ws) if c not in keys]
    return [RECRUITMENT, PERIOD, *scales]


def notes(ws: Workspace) -> dict[str, Any]:
    return dict(ws.get(NOTES) or {})


def open_topics(ws: Workspace) -> list[str]:
    held = notes(ws)
    return [t for t in topics(ws) if t not in held]


def label(topic: str) -> str:
    if topic == RECRUITMENT:
        return "How the people were recruited"
    if topic == PERIOD:
        return "When the data were collected"
    return f"How {topic.removeprefix(SCALE)} is measured"


def _known(call: Call) -> str | None:
    if call.topic in topics(call.ws):
        return None
    return f"{call.topic} is not a topic of this run; the topics are: {', '.join(topics(call.ws))}"


def _alone(call: Call) -> str | None:
    said = [bool(call.statement.strip()), bool(call.quote.strip())]
    if call.silent and any(said):
        return "a topic the documents are silent on has no sentence and no passage"
    if not call.silent and not all(said):
        return "send both a sentence and the passage that backs it, or mark the topic silent"
    return None


def _silence(call: Call) -> str | None:
    """A topic is silent on documents the run opened, or, for a scale, when no passage of them
    names the column: code searched them for it."""
    if not call.silent or documents.opened(call.ws):
        return None
    if call.topic.startswith(SCALE):
        column = call.topic.removeprefix(SCALE)
        if not documents.passages_about(call.ws, [column], limit=1, max_chars=call.min_chars + 50):
            return None
        return (
            f"the documentation names {column} and this run has not opened it; read what it says "
            "of the column with read_document before marking the topic silent"
        )
    return "this run has not opened the documents; read them with read_document first"


def _sentence(call: Call) -> str | None:
    text = call.statement.strip()
    if call.silent or (
        text and len(text) <= MAX_STATEMENT and text.endswith(".") and "..." not in text
    ):
        return None
    return f"the sentence is one of at most {MAX_STATEMENT} characters that ends with a period"


def _stands(call: Call) -> str | None:
    if call.silent or not call.quote.strip():
        return None
    return documents.quote_refusal(call.ws, call.quote, call.min_chars)


def _numbers(call: Call) -> str | None:
    if call.silent:
        return None
    held = set(_NUMBER.findall(documents._flat(call.quote)))
    extra = sorted(set(_NUMBER.findall(call.statement)) - held)
    return f"the sentence holds numbers the passage lacks: {', '.join(extra)}" if extra else None


def _column(call: Call) -> str | None:
    if call.silent or not call.topic.startswith(SCALE) or not call.quote.strip():
        return None
    column = call.topic.removeprefix(SCALE)
    if documents.names_columns(call.ws, call.quote, [column]):
        return None
    return f"the passage does not name {column} or the label the file gave it"


#: The hard rules of ``quote_method``: the tool description prints them and the same list checks
#: the call.
RULES = (
    ToolRule(
        "Name a topic by its id, one of those the argument offers.",
        _known,
        "choose the topic from the ids the argument offers",
    ),
    ToolRule(
        "Send a sentence and the passage that backs it, or mark the topic silent and send neither.",
        _alone,
        "send both, or mark it silent and send neither",
    ),
    ToolRule(
        "A topic is marked silent only after read_document opened the documents, or, for a "
        "scale, when no passage of them names the column.",
        _silence,
        "read the documents with read_document, then note what they say or mark the topic silent",
    ),
    ToolRule(
        f"The sentence is one sentence of at most {MAX_STATEMENT} characters that ends with a "
        "period.",
        _sentence,
        "write one short sentence",
    ),
    ToolRule(
        "The passage is copied exactly from one page of a document read_document gives.",
        _stands,
        "copy the passage again from read_document",
    ),
    ToolRule(
        "Every number of the sentence is in the passage.",
        _numbers,
        "say it without a number the passage does not hold",
    ),
    ToolRule(
        "For a scale, the passage names the column or its label.",
        _column,
        "quote the sentence of the documents that names the column",
    ),
)


def record(ws: Workspace, topic: str, statement: str, quote: str, silent: bool) -> None:
    """Keep the note; the locator of the passage comes from code."""
    entry: dict[str, Any] = {"silent": True}
    if not silent:
        entry = {
            "silent": False,
            "statement": statement.strip(),
            "evidence": documents.evidence_of(ws, quote),
        }
    put(ws, NOTES, {**notes(ws), topic: entry})


def lines(held: dict[str, Any] | None) -> list[str]:
    """The notes as the lines of the data card: each says where it stands and that nobody has
    confirmed it."""
    out = []
    for topic, note in (held or {}).items():
        if note.get("silent"):
            out.append(f"- {label(topic)}: the documents say nothing.")
            continue
        found = note["evidence"]
        out.append(
            f'- {label(topic)}: {note["statement"]} ("{found["quote"]}", {found["locator"]}; '
            "a reading of the documents, not confirmed)"
        )
    return out


def check_method_notes(ws: Workspace) -> CheckResult:
    """Met when every topic has a note or is marked silent; not applicable when no document was
    read."""
    if not documents.documents_of(ws) or not limits_of(ws).read_methods:
        return CheckResult(True, not_applicable=True)
    left = open_topics(ws)
    if not left:
        return CheckResult(True)
    return CheckResult(
        False,
        "these topics of the documentation have no note; state each with quote_method or mark it "
        "silent: " + ", ".join(left),
    )
