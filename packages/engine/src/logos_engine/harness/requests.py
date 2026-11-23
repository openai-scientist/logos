"""What a researcher asked the stage to change, kept until it is done or declined with a reason.

A request is the researcher's words, kept whole. It is open until the stage's agent closes it
with ``answer``: ``done`` names a later action that ended done and wrote an object (the log of the
decisions says so; code cannot judge whether the action meets the words, so the researcher reads
the request beside it), ``declined`` gives a reason the researcher reads. An open request is a
blocking finding of the stage (``findings``): the Platform carries it forward as an obligation."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Any

from logos_contract.base import Severity

from .actions import DecisionEntry, Outcome
from .contract import Actor, Workspace
from .review import HarnessFinding, Verification

#: The workspace object that holds the requests.
REQUESTS = "researcher_requests"
OPEN, DONE, DECLINED = "open", "done", "declined"
CATEGORY = "researcher_request"
#: The shortest reason that declines a request, in characters.
MIN_REASON = 12
#: What opens the list of the researcher's requests with the state of each.
LABEL = "Your requests and where each stands:"


def _plain(text: str) -> str:
    return " ".join(text.split()).casefold()


def held(ws: Workspace) -> list[dict[str, Any]]:
    return [dict(r) for r in (ws.get(REQUESTS) or {}).get("requests") or []]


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
        }
        found.append(request)
        added.append(request)
    if added:
        ws.put(REQUESTS, {"requests": found}, Actor.user)
    return added


def open_of(ws: Workspace) -> list[dict[str, Any]]:
    return [r for r in held(ws) if r["state"] == OPEN]


def lines(ws: Workspace) -> list[str]:
    """Every request with its state, as the researcher reads it: a closed one with the action
    that did it or the reason that declined it."""
    out = []
    for r in held(ws):
        state = {
            OPEN: "still open",
            DONE: f"done by {r['entry']}",
            DECLINED: f"declined: {r['reason']}",
        }[r["state"]]
        out.append(f'- "{r["quote"]}": {state}')
    return out


def findings(ws: Workspace, anchor: str) -> list[HarnessFinding]:
    """A blocking finding for each open request, in the researcher's words."""
    return [
        HarnessFinding(
            category=CATEGORY,
            severity=Severity.blocking,
            anchor=anchor,
            evidence=r["quote"],
            failure_scenario=f"The researcher asked for this and it is not done: {r['quote']}",
            fix=r["quote"],
            verification=Verification.confirmed,
        )
        for r in open_of(ws)
    ]


def answer(
    ws: Workspace,
    entries: Sequence[DecisionEntry],
    request_id: str,
    outcome: str,
    done_by: str = "",
    reason: str = "",
) -> dict[str, Any]:
    """Close the request ``request_id``. ``done`` needs ``done_by``, an action of the decision log
    that ended done and wrote an object after the request was made; ``declined`` needs a reason."""
    found = held(ws)
    request = next((r for r in found if r["id"] == request_id), None)
    if request is None:
        return {"error": f"no request {request_id!r}", "open": [r["id"] for r in open_of(ws)]}
    if outcome == DECLINED:
        if len(reason.strip()) < MIN_REASON:
            return {"error": "declining a request needs the reason the researcher will read"}
        request.update(state=DECLINED, reason=" ".join(reason.split()))
    elif outcome == DONE:
        since = datetime.fromisoformat(request["at"])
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
    for f in findings(ws, anchor):
        if (f.anchor, f.evidence) not in seen:
            risks.append(f.model_dump(mode="json"))
    return {**review, "known_risks": risks}
