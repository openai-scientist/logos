"""The check and the write of a rival explanation a stage adds to a hypothesis: one function that
the ``add_rival`` tool of each stage calls, so the kind, column and quote rules are written once.

The researcher's own rival is the words of an open request of theirs: with a ``request_id`` the
statement must be words of that request, copied as typed; it is recorded as the researcher's and
the request is closed. Without one the rival is the agent's. The record is a decision of kind
``rival`` (``logos_contract.handoff_decisions.RIVAL``); what the rival predicts we would see
(``observable``) is kept in its reason."""

from __future__ import annotations

from collections.abc import Callable, Collection
from typing import Any

from logos_contract.handoff import RivalKind
from logos_contract.handoff_decisions import RIVAL, rival_subject

from .harness import Workspace, requests

KINDS = tuple(k.value for k in RivalKind)

#: ``write(kind=, subject=, value=, by=, reason=, evidence_refs=)`` returns the record in force
#: afterwards (anything with an ``id`` and a ``by``), or None when the writer refused it.
Write = Callable[..., Any]


#: The line that tells the student a hypothesis of theirs on the pair of an earlier one is kept
#: as a rival of that one. The words between the parts are what the language catalog matches.
SAME_PAIR_OF = " of yours uses the same pair "
SAME_PAIR_AS = " as "
SAME_PAIR_SO = ", so it is recorded as a rival of "
SAME_PAIR_BY = "; it is checked by: "


def _plain(text: str) -> str:
    return " ".join(text.split()).casefold()


def add(
    ws: Workspace,
    write: Write,
    *,
    hid: str,
    kind: str,
    statement: str,
    columns: Collection[str],
    dictionary: Collection[str],
    request_id: str = "",
    observable: str = "",
    grounds: Collection[str] = (),
    entry: str,
) -> dict[str, Any]:
    """Check and record one rival of ``hid``; ``{"error": why}`` when nothing was written, else
    ``{"record", "by", "request_closed"}``. ``entry`` names the tool that closes the request."""
    if ws.get("lock") is not None:
        # S2/S4: after the Lock the confirmatory set is fixed; a new rival is an exploratory one
        return {
            "error": "the Lock exists, so a new rival cannot join the confirmatory set; it stays "
            "in the research ledger as an exploratory one"
        }
    if kind not in KINDS:
        return {"error": f"the kind is one of {', '.join(KINDS)}"}
    named = list(dict.fromkeys(columns))
    if unknown := [c for c in named if c not in dictionary]:
        return {"error": f"{', '.join(unknown)} is not a column of the table"}
    words = " ".join(statement.split())
    by, refs, quoted = "agent", [], {}
    if request_id:
        request = next((r for r in requests.open_of(ws) if r["id"] == request_id), None)
        if request is None:
            return {"error": f"no open request {request_id}"}
        if _plain(words) not in _plain(request["quote"]):
            return {
                "error": "the statement is words of the researcher's request, copied as they "
                "typed them"
            }
        # the statement is found word for word in their request: their own quote stands for it
        by, refs = "researcher", [f"request:{request['id']}"]
        quoted = {
            "answer_ref": f"quote:request:{request['id']}",
            "said": request["quote"],
            "quote": words,
        }
    predicts = " ".join(observable.split())
    found = write(
        kind=RIVAL,
        subject=rival_subject(hid, words),
        value={
            "kind": kind,
            "statement": words,
            "columns": named,
            "card_ids": [],
            # what the rival rests on: card ids, finding ids, or "none stated"; never required
            **({"grounds": g} if (g := [str(x) for x in grounds if str(x).strip()]) else {}),
        },
        by=by,
        reason=f"{words} (predicts: {predicts})" if predicts else words,
        evidence_refs=refs,
        **quoted,
    )
    if found is None:
        return {"error": "the record of this rival was refused: a stronger record of it stands"}
    closed = bool(request_id) and requests.close(ws, request_id, entry)
    told: dict[str, Any] = {"record": found.id, "by": found.by, "request_closed": closed}
    if found.by != by:
        told["not_recorded_as_researcher"] = found.reason
    return told
