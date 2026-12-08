"""The independent review of the candidate hypotheses, before the researcher picks the set: the
Skeptic reads every stored hypothesis next to the evidence cards it cites, and code confirms each
finding by its quote. The candidates are the workspace object ``hypotheses``; the selected set
holds the same statements, so it has no review of its own."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from logos_engine.harness import Workspace, object_guard

from logos_hypothesis import ledger
from logos_hypothesis.handoff import cards_with_support
from logos_hypothesis.hypotheses import handed_over, hypotheses_view

OBJECT = "hypotheses"
#: The most characters of the object the reviewer is shown.
MAX_CHARS = 60_000
_PAPER_FIELDS = ("title", "abstract", "year", "doi")
DUTY = (
    "Check each candidate hypothesis against the evidence cards it cites and the other cards of "
    "its cell, listed after them (when only indexed, read the full cards by id in cards): "
    "a hypothesis stronger than "
    "its cards support; a hypothesis the other cards of its cell contradict and that does not "
    "say so; a statement so vague that no "
    "result could contradict it, so the hypothesis cannot fail; a confounder that the cards "
    "name but the hypothesis leaves out; causal words (causes, raises, leads to) for a claim "
    "type that is an association; a hypothesis that rests on an effect whose quote_support "
    "verdict is partial or no (its quote may not say what the card says); a confounder or another "
    "explanation that the cards name and the rivals of the hypothesis leave out; a statement that "
    "claims more than an association while every rival but the one the table cannot measure is "
    "one the table cannot tell apart; a rival with no prediction that would tell it from the "
    "hypothesis (review_facts lists them); a review that included few or no studies "
    "(review_facts counts them) and stopped without changing its search terms by concept (a "
    "protocol version of 1 shows no amendment). The last two are advice to the researcher: report "
    "them at most as minor. Batch the relevant cards using keys, then read papers by card id "
    "when a claim needs checking against the source rather than its card. Return distinct "
    "findings with the exact quote and one concise reason and fix "
    "each. Where the evidence supports the claim, move to the next candidate."
)


def reviewed(ws: Workspace) -> dict[str, Any] | None:
    """The candidates and an index of their cited and cell cards, whose complete records are
    available by id. A source card is read once instead of repeated in the opening context and
    again in a tool result; ``None`` while no candidate is stored."""
    candidates = ws.get(OBJECT)
    if not candidates:
        return None
    cited = {
        c for h in candidates for step in h["evidence_trail"] for c in step.get("card_ids") or []
    }
    pairs = {(h.get("exposure"), h.get("outcome")) for h in candidates}
    of_cells = {
        c
        for cell in (ws.get("evidence_map") or {}).get("cells") or []
        if (cell["exposure"], cell["outcome"]) in pairs
        for c in cell["card_ids"]
    }
    relevant = cited | of_cells
    readable = getattr(getattr(ws.ctx, "settings", None), "review_read_turns", None) != 0
    cards = [
        {"card_id": c["card_id"]}
        if readable
        else {k: v for k, v in c.items() if v and v != {"value": None, "quote": None}}
        for c in cards_with_support(ws)
        if c["card_id"] in relevant
    ]
    cards.sort(key=lambda c: c["card_id"] not in cited)
    return {
        "candidates": hypotheses_view(ws, candidates),
        "evidence_cards": cards,
        "review_facts": facts(ws, candidates),
    }


def left_out(ws: Workspace) -> Callable[[str], bool]:
    """Whether a finding's anchor (``hypotheses.candidates.<i>...``, the order of ``reviewed``)
    names a candidate outside the set the stage hands over. Nothing is left out while no set is
    held."""
    ids = set((handed_over(ws) or {}).get("ids") or [])
    candidates = ws.get(OBJECT) or []

    def out(anchor: str) -> bool:
        obj, _, rest = anchor.partition(".")
        field, _, index = rest.partition(".")
        position = index.partition(".")[0]
        if not ids or obj != OBJECT or field != "candidates" or not position.isdigit():
            return False
        i = int(position)
        return i < len(candidates) and candidates[i].get("id") not in ids

    return out


def facts(ws: Workspace, candidates: list[dict[str, Any]]) -> dict[str, Any]:
    """What code counted of the review and the rivals, for the reviewer to weigh: how many studies
    were included, how often the protocol was amended (a new version changes the terms or the
    criteria) and which rivals state no prediction."""
    protocol = ws.get("protocol") or {}
    held = ws.get("rivals") or {}
    return {
        "included_studies": sum(s["include"] for s in ws.get("screening") or []),
        "protocol_version": protocol.get("version", 0),
        "search_strings": len(protocol.get("search_strings") or []),
        "rivals_without_prediction": [
            f"{h['id']} rival {n}: {r.get('statement', '')}"
            for h in candidates
            for n, r in enumerate((held.get(h["id"]) or {}).get("rivals") or [], start=1)
            if not r.get("prediction")
        ],
    }


def readable(ws: Workspace) -> dict[str, Any]:
    """The stored records the reviewer may read: every card with its quote support, and the title,
    abstract, year and DOI of the paper behind each card (the source every quote is checked
    against), both by card id."""
    papers = {r["record_id"]: r for r in ws.get("records") or []}
    cards = cards_with_support(ws)
    return {
        "cards": {c["card_id"]: c for c in cards},
        "papers": {
            c["card_id"]: {k: papers[c["record_id"]].get(k) for k in _PAPER_FIELDS}
            for c in cards
            if c["record_id"] in papers
        },
    }


SKEPTIC = object_guard(
    "the Skeptic",
    {"overclaim", "testability", "confounding", "evidence_fit"},
    DUTY,
    reviewed,
    object_name=OBJECT,
    max_chars=MAX_CHARS,
    records=readable,
    addresses=ledger.held,
    outage_as_gap=True,
)
