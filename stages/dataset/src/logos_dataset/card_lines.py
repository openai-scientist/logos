"""The lines a researcher asked to put on the data card: a limit of the data or a note about it.

A request of a send-back note often asks the card to state something code computes nothing about (a
question read as causal, data taken once, a reading of the zeros). The agent adds the line with the
tool ``add_card_line``; the words of the line are the researcher's own, copied from the request
that asked for them, so the card never states as the researcher's something they did not say. A
limit also joins the limits of the table in the snapshot, where the later stages read it."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from logos_engine.harness import Workspace, requests
from logos_engine.harness.tool_rules import ToolRule

from logos_dataset.workspace import put

LINES = "card_lines"
LIMIT, NOTE = "limit", "note"
KINDS = (LIMIT, NOTE)
MAX_TEXT = 300
#: How a limit of the researcher opens in the limits of the table.
LIMIT_PREFIX = "you asked the card to state this limit: "


@dataclass
class Call:
    """What ``add_card_line`` is asked to check."""

    ws: Workspace
    request: str
    kind: str
    text: str


def held(ws: Workspace) -> list[dict[str, Any]]:
    return list(ws.get(LINES) or [])


def _request(call: Call) -> dict[str, Any] | None:
    return next((r for r in requests.held(call.ws) if r["id"] == call.request), None)


def _known(call: Call) -> str | None:
    if _request(call) is not None:
        return None
    return (
        f"no request {call.request!r}; the requests are {[r['id'] for r in requests.held(call.ws)]}"
    )


def _kind(call: Call) -> str | None:
    return None if call.kind in KINDS else f"the kind is one of {', '.join(KINDS)}"


def _short(call: Call) -> str | None:
    text = call.text.strip()
    if text and len(text) <= MAX_TEXT:
        return None
    return f"the text is empty or longer than {MAX_TEXT} characters"


def _theirs(call: Call) -> str | None:
    found = _request(call)
    if found is None or not call.text.strip():
        return None
    if " ".join(call.text.split()).casefold() in " ".join(found["quote"].split()).casefold():
        return None
    return "the text is not in the words of the request: copy the part of it the card should state"


RULES = (
    ToolRule("Name a request of the researcher by its id.", _known, "name an id from the requests"),
    ToolRule("The kind is limit or note.", _kind, "choose limit or note"),
    ToolRule(
        f"The text is at most {MAX_TEXT} characters.", _short, "send a shorter part of the request"
    ),
    ToolRule(
        "The text is copied from the words of the request, not rewritten.",
        _theirs,
        "copy the part of the request that states it",
    ),
)


def record(call: Call) -> None:
    """Keep the line, once, as the researcher's own words."""
    text = " ".join(call.text.split())
    found = held(call.ws)
    if any(r["kind"] == call.kind and r["text"] == text for r in found):
        return
    entry = {"request": call.request, "kind": call.kind, "text": text, "by": "researcher"}
    put(call.ws, LINES, [*found, entry])


def lines(found: list[dict[str, Any]] | None) -> list[str]:
    """The lines as the card prints them, each with who said it and the request that asked."""
    return [
        f"- {'Limit' if r['kind'] == LIMIT else 'Note'}: {r['text']} "
        f"(your words, request {r['request']})"
        for r in found or []
    ]


def limits(found: list[dict[str, Any]] | None) -> list[str]:
    """The limits among the lines, as the limits of the table state them."""
    return [f"{LIMIT_PREFIX}{r['text']}" for r in found or [] if r["kind"] == LIMIT]
