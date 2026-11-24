"""The researcher's typed words about where the data came from, read into the parts of the
provenance record. One constrained model call sorts the words: for each part it states, a value
and the quote it took the value from. Code keeps a part only when its quote is found, word for
word, in what the researcher typed and its value is that quote (a DOI without its prefix and a
licence in its usual spelling are the only changes allowed); so the model adds no fact. What is
kept is a proposal with its quotes: the researcher sees it on a screen of its own, and only their
approval records it. A DOI in the words goes through the DataCite lookup, which never runs for
data that stays local or has strict disclosure, and sends the DOI alone."""

from __future__ import annotations

import re
from typing import Any, Literal

from logos_engine import Finish, RunContext
from logos_engine.framing import frame, nonce_for
from logos_engine.harness import Actor, Workspace
from logos_engine.harness.calls import CallSpec, call_blocking
from logos_engine.harness.tool_rules import ToolRule, violations
from pydantic import BaseModel

from logos_dataset import documents, record
from logos_dataset.ask import REPAIRS, SUBMIT, prompt_json, repair_problems
from logos_dataset.prompts import load, render
from logos_dataset.record import FIELDS, STATE_PREFIX
from logos_dataset.tools import data_source
from logos_dataset.tools.provenance import _FIELD_MAX, DOCS_READ, PROPOSED, ProvenanceArgs
from logos_dataset.workspace import put

#: The parts the words can state. The kind of data is not one: it is a choice of code's list, not a
#: passage of the words.
READABLE = tuple(part for part in FIELDS if part != "data_kind")


class Item(BaseModel):
    part: Literal[READABLE]  # type: ignore[valid-type]
    value: str
    quote: str


class Reading(BaseModel):
    parts: list[Item]


def _squeezed(text: str) -> str:
    return " ".join(text.split()).casefold()


def _letters(text: str) -> str:
    return re.sub(r"\W+", "", text).casefold()


def _field(item: Any, key: str) -> str:
    value = item.get(key) if isinstance(item, dict) else None
    return value.strip() if isinstance(value, str) else ""


def stated_value(part: str, value: str, quote: str) -> str | None:
    """The value code keeps for ``part``: the value as it stands in the quote, or None when the
    quote does not hold it. A DOI is the one the quote spells, without a prefix; a licence may be
    spelled differently (CC-BY-4.0 for CC BY 4.0) as long as its letters and digits are the
    quote's."""
    value = value.strip()
    if not value:
        return None
    if part == "doi":
        found = re.search(re.escape(data_source._normal(value)), quote, re.IGNORECASE)
        return found.group(0) if found and data_source._DOI.match(found.group(0)) else None
    if part == "licence":
        return value if _letters(value) and _letters(value) in _letters(quote) else None
    return value if _squeezed(value) in _squeezed(quote) else None


def _known(subject: tuple[str, Any]) -> str | None:
    return None if _field(subject[1], "part") in READABLE else "an item names a part not given"


def _quoted(subject: tuple[str, Any]) -> str | None:
    words, item = subject
    quote = _field(item, "quote")
    if quote and _squeezed(quote) in _squeezed(words):
        return None
    return "a quote is not in the researcher's words"


def _taken(subject: tuple[str, Any]) -> str | None:
    _, item = subject
    if stated_value(_field(item, "part"), _field(item, "value"), _field(item, "quote")):
        return None
    return "a value is not what its quote says"


def _fits(subject: tuple[str, Any]) -> str | None:
    value = _field(subject[1], "value")
    if len(value) > _FIELD_MAX or record.is_placeholder(value):
        return f"a value is longer than {_FIELD_MAX} characters or says nothing was said"
    return None


RULES = (
    ToolRule("Each item names a part that was given.", _known, "use a part as given"),
    ToolRule(
        "Each quote is copied exactly from the researcher's words.",
        _quoted,
        "copy the quote again from the words, without a change",
    ),
    ToolRule(
        "Each value is what its quote says: the same words, a DOI without its prefix, or a "
        "licence in its usual spelling.",
        _taken,
        "take the value from the quote without a change",
    ),
    ToolRule(
        f"Each value is at most {_FIELD_MAX} characters and states something.",
        _fits,
        "leave the part out",
    ),
)

CALL = CallSpec(
    "read_provenance_words",
    RULES,
    "the parts stay as they were",
    timeout_s=60,
)


def problems(words: str, item: Any) -> list[str]:
    """What is wrong with one item of an answer; empty when code keeps it."""
    label = _field(item, "part") or "item"
    return [f"{label}: {p}" for _, p in violations(RULES, (words, item))]


def _check(words: str, repair: str):
    def validate(args: dict[str, Any], trace: Any) -> tuple[Reading | None, list[str]]:
        given = args.get("parts")
        if not isinstance(given, list):
            return None, repair_problems(repair, ["send parts as a list"])
        errors = {_field(i, "part") or "item": problems(words, i) for i in given}
        errors = {k: v for k, v in errors.items() if v}
        if errors and not trace.final:
            return None, repair_problems(repair, errors)
        kept = []
        if not given:
            trace.dropped.append("the model stated no part of the words")
        for i in given:
            if found := problems(words, i):
                trace.dropped.extend(found)
            else:
                part, quote = _field(i, "part"), _field(i, "quote")
                value = stated_value(part, _field(i, "value"), quote) or ""
                kept.append(Item(part=part, value=value, quote=quote))
        return Reading(parts=kept), []

    return validate


def _news(ws: Workspace, kept: dict[str, dict[str, str]]) -> dict[str, dict[str, str]]:
    """The parts that differ from what the researcher confirmed already."""
    stored = ws.get("provenance") or {}

    def held(part: str, value: str) -> bool:
        return stored.get(STATE_PREFIX + part) == "confirmed" and stored.get(part) == value

    return {part: said for part, said in kept.items() if not held(part, said["value"])}


def read(ctx: RunContext, ws: Workspace, words: str) -> dict[str, dict[str, str]]:
    """Read ``words`` into parts, each with its value and quote, keep the proposal in the
    workspace and look up a DOI the words hold. The parts kept, by part; empty when the words state
    none or the model fails. Runs in a worker thread (it makes a blocking model call)."""
    found = _extract(ctx, words, "read-provenance-words", "the researcher's words")
    kept = _news(ws, found)
    if not kept:
        return {}
    earlier = (ws.get(PROPOSED) or {}).get("parts") or {}
    said = words.strip()
    put(ws, PROPOSED, {"words": said, "parts": {**earlier, **kept}, "shown": False}, Actor.code)
    if "doi" in kept:
        doi = data_source.ProposeArgs(doi=kept["doi"]["value"])
        data_source.propose_from(ctx, ws, doi, [words])
    return kept


_DOC_CHARS = 12000


def read_documents(ctx: RunContext, ws: Workspace) -> dict[str, dict[str, str]]:
    """For data the researcher uploaded: read the uploaded documentation (codebook, README) into
    the parts of the provenance record with the same constrained call as the researcher's words,
    once. A part is kept only with its quote from the documentation. A DOI it names is resolved by
    the given-DOI lookup; a citation in plain text is kept as written. Nothing is asked."""
    if ws.get(DOCS_READ) is not None or not data_source.uploaded(ws):
        return {}
    words = "\n\n".join(d["text"] for d in documents.documents_of(ws))[:_DOC_CHARS].strip()
    found = (
        _extract(ctx, words, "read-provenance-documents", "the uploaded documentation")
        if words
        else {}
    )
    put(ws, DOCS_READ, {"parts": found}, Actor.code)
    if "doi" in found:
        given = data_source.ProposeArgs(doi=found["doi"]["value"], quote=found["doi"]["quote"])
        data_source.propose_from(ctx, ws, given)
    return found


def review_lines(ws: Workspace) -> list[str]:
    """The block of the stage review that shows what code read of the uploaded documentation:
    each part with its quote, and how to correct it. Nothing is asked."""
    read = (ws.get(DOCS_READ) or {}).get("parts") or {}
    if not read:
        return []
    return [
        "Agent đã đọc từ tài liệu của bạn:",
        *[f'- {record.label(p)}: {s["value"]} (trích: "{s["quote"]}")' for p, s in read.items()],
        "Sai thì sửa (sửa qua ghi chú).",
    ]


def _extract(
    ctx: RunContext, words: str, nonce_name: str, source: str
) -> dict[str, dict[str, str]]:
    """The parts ``words`` state, each with its value and the quote it was taken from. ``source``
    says what the text is, and the quote must come from that text."""
    words = words.strip()
    if not words:
        return {}
    template = load("provenance_words")
    meaning = [{"part": p, "meaning": ProvenanceArgs.model_fields[p].description} for p in READABLE]
    task = render(
        template["user"],
        parts=prompt_json(meaning),
        source=source,
        words=frame(words, nonce_for(ctx, nonce_name)),
    )
    result = call_blocking(
        ctx,
        CALL,
        role="stage",
        system=template["system"],
        task=task,
        finish=Finish(
            Reading, lambda output, trace: [], validate=_check(words, template["repair"])
        ),
        repairs=REPAIRS,
        finish_name=SUBMIT,
    )
    if result is None or result.output is None:
        return {}
    found: dict[str, dict[str, str]] = {}
    for item in result.output.parts:
        found.setdefault(item.part, {"value": item.value, "quote": item.quote})
    return found
