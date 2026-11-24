"""What a researcher asked the stage to change, kept until it is done or declined with a reason.

A request is the researcher's words, kept whole. It is open until the stage's agent closes it
with ``answer``: ``done`` names a later action that ended done and wrote an object (the log of the
decisions says so; code cannot judge whether the action meets the words, so the researcher reads
the request beside it), ``declined`` gives a reason the researcher reads. An open request is a
blocking finding of the stage (``findings``): the Platform carries it forward as an obligation.

The agent may also bind a request to the records it asks for (``bind``). Code then closes it
(``close_by_records``) when every bound item has the researcher's own record made after the
request; the researcher sees the binding and can reopen the request by naming its id."""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from typing import Any

from logos_contract.base import Severity

from .actions import DecisionEntry, Outcome
from .checkpoint import Checkpoint
from .contract import Actor, Workspace
from .review import HarnessFinding, Verification

#: The workspace object that holds the requests.
REQUESTS = "researcher_requests"
OPEN, DONE, DECLINED = "open", "done", "declined"
CATEGORY = "researcher_request"
#: The shortest reason that declines a request, in characters.
MIN_REASON = 12
#: The most characters of a request's words shown in its reply line.
SHOWN_CHARS = 160
#: What opens the list of the researcher's requests with the state of each.
LABEL = "Your requests and where each stands:"
#: What opens the agent's reading of a request: the records it understood the request to ask for.
BIND_LABEL = "I understood your request as these records (tell me if that is wrong):"
#: The words that say where a request stands, after its quote.
STILL_OPEN = "still open"
DONE_BY = "done by "
#: The outcome that says the ledger already holds what a request asks for, and the words that open
#: its reply (the id of the record follows).
RECORDED = "recorded"
ALREADY_RECORDED = "already recorded ("
#: The line of what the agent decided when a request is already on record: it is no refusal. The
#: request is stored as declined; only these words differ.
RECORDED_HEAD = 'Your request "'
RECORDED_UNDO = " If that record is wrong, say so in your note at this review."
DECLINED_WORDS = "declined: "
PARTLY_DONE = "partly done ("
CONFIRMED_BY_YOU = " confirmed by you)"
#: Why a request the agent had no budget left for was closed by code, not by the agent.
NOT_DONE_BUDGET = "not done: the revision ran out of budget"
#: The line of what the agent decided when it declines a request: the request, the reason, and
#: how to have it done after all.
DECLINED_HEAD = 'Declined your request "'
DECLINED_MID = '": '
DECLINED_UNDO = " To have it done, say so in your note at this review."


def _plain(text: str) -> str:
    return " ".join(text.split()).casefold()


def held(ws: Workspace) -> list[dict[str, Any]]:
    return [dict(r) for r in (ws.get(REQUESTS) or {}).get("requests") or []]


def agent_view(value: Mapping[str, Any]) -> dict[str, Any]:
    """The requests as an agent reads them: each without its ``baseline``, the id of every record
    the ledger held when it was made. Code keeps those to tell a later record from an earlier one;
    on a long ledger they are most of the object, and an agent that reads it in pieces of a few
    thousand characters never reaches the words of the later requests."""
    return {
        **value,
        "requests": [
            {k: v for k, v in r.items() if k != "baseline"} for r in value.get("requests") or []
        ],
    }


def add(ws: Workspace, quotes: Sequence[str], stage: str) -> list[dict[str, Any]]:
    """Keep each of ``quotes`` as an open request of ``stage``, once; the requests kept now."""
    found = held(ws)
    known = {(r["stage"], _plain(r["quote"])) for r in found if r["state"] == OPEN}
    added = []
    for quote in quotes:
        text = " ".join(quote.split())
        if not text or (stage, _plain(text)) in known:
            continue
        known.add((stage, _plain(text)))
        request = {
            "id": f"Q{len(found) + 1}",
            "quote": text,
            "stage": stage,
            "state": OPEN,
            "entry": "",
            "reason": "",
            "at": datetime.now(UTC).isoformat(),
            "baseline": [r.id for r in _records(ws)],
        }
        found.append(request)
        added.append(request)
    if added:
        ws.put(REQUESTS, {"requests": found}, Actor.user)
    return added


def split(note: str) -> list[str]:
    """The requests a note makes: one for each numbered part or line of it, as typed."""
    from ..statements import parts  # noqa: PLC0415 - the statements module imports the harness

    return parts(note) or [note]


def unanswered(ws: Workspace) -> list[str]:
    """The refusal of a stage's finish while a request of the researcher is open, one problem
    that names each: empty when every request is closed."""
    if not (waiting := open_of(ws)):
        return []
    return [
        f"{len(waiting)} request(s) of the researcher are still open "
        f"({', '.join(r['id'] for r in waiting)}). Close each with answer_request, done by a tool "
        "that changed the work or declined with a reason they read, then call finish again"
    ]


def plain(entry: str, words: Callable[[str], str] | None = None) -> str:
    """What a request was done by, in words a researcher reads: the checkpoint words of the tool
    when ``words`` gives them, else the tool's name without its prefix and underscores. An entry
    that is no tool name (``your own answer``) stays as it is."""
    if "." not in entry:
        return entry
    return (words(entry) if words is not None else "") or entry.partition(".")[2].replace("_", " ")


def checkpoint_words(checkpoints: Mapping[str, Checkpoint]) -> Callable[[str], str]:
    """``words`` for ``plain``: what the checkpoint of the action says it decides, cut at its
    first clause and written as a phrase after "done by"; empty for an action with no
    checkpoint."""

    def words(action: str) -> str:
        found = checkpoints.get(action)
        said = re.split(r"[.:;]", found.decides, maxsplit=1)[0].strip() if found else ""
        return said[:1].lower() + said[1:]

    return words


def unfinished(ws: Workspace) -> list[dict[str, Any]]:
    """The requests code closed because the revision ran out of budget."""
    return [r for r in held(ws) if r["state"] == DECLINED and r["reason"] == NOT_DONE_BUDGET]


def close_unfinished(ws: Workspace) -> list[str]:
    """Close each open request as not done for lack of budget, once; the ids closed. It is code's
    word, not the agent's, and the researcher can reopen the request by naming its id."""
    found = held(ws)
    closed = []
    for r in found:
        if r["state"] == OPEN:
            r.update(state=DECLINED, reason=NOT_DONE_BUDGET)
            closed.append(r["id"])
    if closed:
        ws.put(REQUESTS, {"requests": found}, Actor.code)
    return closed


def reply_lines(
    ws: Workspace,
    ids: Sequence[str],
    head: str,
    tail: str,
    words: Callable[[str], str] | None = None,
) -> list[str]:
    """One line for each of the requests ``ids`` that is done, still open or not done for lack of
    budget, in the order of the ids, as the researcher reads it on the next screen: ``head`` and
    the request's words, then where it stands, then ``tail``. A request the agent declined has its
    own line (``answer``)."""
    asked = {r["id"]: r for r in held(ws)}
    out = []
    for i in ids:
        r = asked.get(i)
        if r is None or (r["state"] == DECLINED and r["reason"] != NOT_DONE_BUDGET):
            continue
        if r["state"] == DONE:
            said = f"{DONE_BY}{plain(r['entry'], words)}."
        else:
            said = f"{NOT_DONE_BUDGET}." if r["state"] == DECLINED else f"{STILL_OPEN}."
        quote = " ".join(r["quote"].split())
        if len(quote) > SHOWN_CHARS:
            quote = quote[:SHOWN_CHARS].rsplit(" ", 1)[0] + "..."
        out.append(f'{head}{quote}": {said}{tail}')
    return out


def open_objections(ws: Workspace, typed: str, stage: str) -> list[dict[str, Any]]:
    """Open a request for each line of the researcher's ``typed`` words that is an objection
    (``researcher_additions``), once: the request carries the line as typed and closes as any
    request does. The requests opened now."""
    from ..researcher_additions import OBJECTION, read  # noqa: PLC0415 - it imports the harness

    return add(ws, [a.quote for a in read(typed) if a.kind == OBJECTION], stage)


def open_of(ws: Workspace) -> list[dict[str, Any]]:
    return [r for r in held(ws) if r["state"] == OPEN]


def _since(request: dict[str, Any]) -> datetime:
    return _moment(request.get("since") or request["at"])


def _moment(text: str) -> datetime:
    moment = datetime.fromisoformat(text)
    return moment if moment.tzinfo else moment.replace(tzinfo=UTC)


def matched(request: dict[str, Any], records: Sequence[Any]) -> list[bool]:
    """For each item the request is bound to: whether the researcher's own confirmed record of
    that kind and subject was made after the request. A record's ``at`` is a day, not a moment,
    so the order is kept by the records themselves: one the request did not find when it was made
    (``baseline``) is later. The agent's record never counts."""
    before = set(request.get("baseline") or ())
    return [
        any(
            r.kind == bind["kind"]
            and r.subject == bind["subject"]
            and r.by == "researcher"
            and r.status == "confirmed"
            and r.id not in before
            for r in records
        )
        for bind in request.get("binds") or []
    ]


def bind(ws: Workspace, request_id: str, items: Sequence[dict[str, str]]) -> dict[str, Any]:
    """Bind the request to the records it asks for, each ``{kind, subject}`` in the ledger's own
    words. The agent proposes the reading; the researcher sees it, and only the researcher's own
    records close the request (``close_by_records``)."""
    found = held(ws)
    request = next((r for r in found if r["id"] == request_id), None)
    if request is None:
        return {"error": f"no request {request_id!r}", "open": [r["id"] for r in open_of(ws)]}
    clean = [
        {"kind": str(i.get("kind", "")).strip(), "subject": str(i.get("subject", "")).strip()}
        for i in items
    ]
    if not clean or not all(i["kind"] and i["subject"] for i in clean):
        return {"error": "bind each request to at least one {kind, subject} of the records"}
    request["binds"] = clean
    ws.put(REQUESTS, {"requests": found}, Actor.agent)
    return {"ok": True, "request": request_id, "binds": clean}


def close_by_records(ws: Workspace, records: Sequence[Any]) -> list[str]:
    """Close each open request whose every bound item has the researcher's own record made at or
    after it; the ids closed. A request bound to nothing, or to an item with no such record, stays
    open: the model never has to remember."""
    found = held(ws)
    closed = []
    for r in found:
        if r["state"] != OPEN or not r.get("binds"):
            continue
        if all(matched(r, records)):
            r.update(state=DONE, entry="your own answer")
            closed.append(r["id"])
    if closed:
        ws.put(REQUESTS, {"requests": found}, Actor.code)
    return closed


def _records(ws: Workspace) -> list[Any]:
    from .. import decisions  # noqa: PLC0415 - decisions imports the harness package

    # before a stage's first record its records are those it was built on (the snapshot of the
    # hypothesis stage), the same fallback the stage ledgers use
    snapshot = ws.get("snapshot")
    upstream = (snapshot.get("decisions") if isinstance(snapshot, dict) else None) or []
    return decisions.of_workspace(ws, upstream)


def settle(ws: Workspace) -> list[str]:
    """``close_by_records`` over the records of the stage."""
    return close_by_records(ws, _records(ws)) if any(r.get("binds") for r in held(ws)) else []


def reopen(ws: Workspace, text: str) -> list[str]:
    """Reopen each closed request whose id the researcher's ``text`` names; the ids reopened. It
    is the researcher's own record: the request counts records made from now on."""
    found = held(ws)
    reopened = []
    for r in found:
        if r["state"] != OPEN and re.search(rf"(?<!\w){re.escape(r['id'])}(?!\w)", text):
            r.update(
                state=OPEN,
                entry="",
                reason="",
                since=datetime.now(UTC).isoformat(),
                baseline=[x.id for x in _records(ws)],
            )
            reopened.append(r["id"])
    if reopened:
        ws.put(REQUESTS, {"requests": found}, Actor.user)
    return reopened


def lines(
    ws: Workspace,
    records: Sequence[Any] | None = None,
    words: Callable[[str], str] | None = None,
) -> list[str]:
    """Every request with its state, as the researcher reads it: a closed one with the action
    that did it or the reason that declined it. A bound request shows the agent's reading of it,
    so the researcher can correct it, and, while open, how many of its items are answered."""
    if records is None:
        records = _records(ws) if any(r.get("binds") for r in held(ws)) else []
    out = []
    for r in held(ws):
        state = {
            OPEN: STILL_OPEN,
            DONE: f"{DONE_BY}{plain(r['entry'], words)}",
            DECLINED: r["reason"]
            if r["reason"] == NOT_DONE_BUDGET or r["reason"].startswith(ALREADY_RECORDED)
            else f"{DECLINED_WORDS}{r['reason']}",
        }[r["state"]]
        binds = r.get("binds") or []
        if binds and r["state"] == OPEN and (n := sum(matched(r, records))):
            state = f"{PARTLY_DONE}{n}/{len(binds)}{CONFIRMED_BY_YOU}"
        line = f'- {r["id"]} "{r["quote"]}": {state}'
        if binds:
            reading = "; ".join(f"{b['kind']} {b['subject']}" for b in binds)
            line += f"\n  {BIND_LABEL} {reading}"
        out.append(line)
    return out


def findings(ws: Workspace, anchor: str, *, carried: bool = False) -> list[HarnessFinding]:
    """A blocking finding for each open request, and with ``carried`` for each one not done for
    lack of budget too. The researcher's words are the evidence, once."""
    return [
        HarnessFinding(
            category=CATEGORY,
            severity=Severity.blocking,
            anchor=anchor,
            evidence=r["quote"],
            failure_scenario="The researcher asked for this and it is not done.",
            fix="Do what the request asks, or decline it with a reason the researcher reads.",
            verification=Verification.confirmed,
        )
        for r in [*open_of(ws), *(unfinished(ws) if carried else [])]
    ]


def declined_line(request: Mapping[str, Any]) -> str:
    """The line of what the agent decided for a request it closed with a reason (``answer``):
    the request is on record already, or declined."""
    if request["reason"].startswith(ALREADY_RECORDED):
        return f"{RECORDED_HEAD}{request['quote']}{DECLINED_MID}{request['reason']}{RECORDED_UNDO}"
    return f"{DECLINED_HEAD}{request['quote']}{DECLINED_MID}{request['reason']}{DECLINED_UNDO}"


def declined_lines(ws: Workspace) -> list[str]:
    """The decided line of each request the agent closed with its own reason, not for lack of
    budget: what the next stage's first screen carries for them."""
    closed = [r for r in held(ws) if r["state"] == DECLINED and r["reason"] != NOT_DONE_BUDGET]
    return [declined_line(r) for r in closed]


def answer(
    ws: Workspace,
    entries: Sequence[DecisionEntry],
    request_id: str,
    outcome: str,
    done_by: str = "",
    reason: str = "",
    record: str = "",
) -> dict[str, Any]:
    """Close the request ``request_id``. ``done`` needs ``done_by``, an action of the decision log
    that ended done and wrote an object after the request was made, and is never allowed for a
    bound request (``close_by_records`` closes that); ``declined`` needs a reason; ``recorded``
    says the ledger already holds what the request asks for and needs the id of that record, which
    must exist."""
    found = held(ws)
    request = next((r for r in found if r["id"] == request_id), None)
    if request is None:
        return {"error": f"no request {request_id!r}", "open": [r["id"] for r in open_of(ws)]}
    if outcome == RECORDED:
        cited = record.strip()
        if not cited or cited not in {r.id for r in _records(ws)}:
            return {
                "error": f"the ledger has no record {cited!r}: cite the id of a record that "
                "holds what the request asks for, or decline with a reason",
            }
        outcome = DECLINED
        reason = f"{ALREADY_RECORDED}{cited}): {reason.strip()}"
    if outcome == DECLINED:
        if len(reason.strip()) < MIN_REASON:
            return {"error": "declining a request needs the reason the researcher will read"}
        request.update(state=DECLINED, reason=" ".join(reason.split()))
        # the researcher reads the refusal and its reason among what the agent decided
        ws.note_decided(declined_line(request))
    elif outcome == DONE:
        if request.get("binds"):
            return {
                "error": "this request is bound to records only the researcher can make: it "
                "closes when they have made every one, or decline it with a reason",
            }
        since = _since(request)
        action = done_by.strip()
        entry = next(
            (
                e
                for e in reversed(entries)
                if e.at >= since
                and e.outcome is Outcome.done
                and e.affected
                and action
                and (e.action == action or e.action.endswith(f".{action}"))
            ),
            None,
        )
        if entry is None:
            return {
                "error": "done needs an action of yours made after the request that ended done "
                "and changed the work: name it in done_by, or decline with a reason",
            }
        request.update(state=DONE, entry=entry.action)
    else:
        return {"error": "the outcome is done or declined"}
    ws.put(REQUESTS, {"requests": found}, Actor.user)
    return {"ok": True, "request": request_id, "state": request["state"]}


def close(ws: Workspace, request_id: str, entry: str) -> bool:
    """Mark the open request ``request_id`` done by ``entry``, a tool that has just written what
    the request asked for (its own record is the proof, so no later log line is needed); False when
    no such request is open."""
    found = held(ws)
    request = next((r for r in found if r["id"] == request_id and r["state"] == OPEN), None)
    if request is None:
        return False
    request.update(state=DONE, entry=entry)
    ws.put(REQUESTS, {"requests": found}, Actor.user)
    return True


def carry(review: dict[str, Any] | None, ws: Workspace, anchor: str) -> dict[str, Any]:
    """The review record with each open request among its known risks, once: every known risk is
    published as a blocking finding."""
    review = review if review is not None else {"rounds": 0, "findings": [], "known_risks": []}
    risks = list(review.get("known_risks") or [])
    seen = {(r["anchor"], r["evidence"]) for r in risks}
    for f in findings(ws, anchor, carried=True):
        if (f.anchor, f.evidence) not in seen:
            risks.append(f.model_dump(mode="json"))
    return {**review, "known_risks": risks}
