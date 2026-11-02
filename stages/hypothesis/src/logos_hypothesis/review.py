"""The independent review of the candidate hypotheses, before the researcher picks the set: the
Skeptic reads every stored hypothesis next to the evidence cards it cites, and code confirms each
finding by its quote. The candidates are the workspace object ``hypotheses``; the selected set
holds the same statements, so it has no review of its own."""

from __future__ import annotations

from typing import Any

from logos_engine.harness import Workspace, object_guard

from logos_hypothesis.handoff import cards_with_support

OBJECT = "hypotheses"
#: The most characters of the object the reviewer is shown.
MAX_CHARS = 60_000
_PAPER_FIELDS = ("title", "abstract", "year", "doi")
DUTY = (
    "Check each candidate hypothesis against the evidence cards it cites (abstract-level quotes "
    "and effects): a hypothesis stronger than its cards support; a falsification zone that no "
    "result could fall outside of, so the hypothesis cannot fail; a confounder that the cards "
    "name but the hypothesis leaves out; causal words (causes, raises, leads to) for a claim "
    "type that is an association; a hypothesis that rests on an effect whose quote_support "
    "verdict is partial or no (its quote may not say what the card says)."
)


def reviewed(ws: Workspace) -> dict[str, Any] | None:
    """The stored candidate hypotheses and the cards they cite; ``None`` while none is stored."""
    candidates = ws.get(OBJECT)
    if not candidates:
        return None
    cited = {
        c for h in candidates for step in h["evidence_trail"] for c in step.get("card_ids") or []
    }
    cards = [c for c in cards_with_support(ws) if c["card_id"] in cited]
    return {"candidates": candidates, "evidence_cards": cards}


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
)
