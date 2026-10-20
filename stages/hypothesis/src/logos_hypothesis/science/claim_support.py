"""Claim-support check: does each evidence card a hypothesis cites support its claim?

One ``decide`` call per hypothesis answers one question per cited card (at most ``MAX_CARDS``).
An ``unrelated`` card is a major finding (never blocking: a hypothesis may stand as a
conjecture), a ``partial`` one a minor note, a ``supports`` one nothing. ``support_labels`` turns
the answers into one label per hypothesis, recorded with it (evidence support is a label, not a
gate). When no provider answers (source ``default``) the pair is a gap, never a finding. The
model's confidence is recorded but never used to decide (it is not calibrated).
"""

from __future__ import annotations

from typing import Any

from logos_engine import Question, RunContext, decide

#: Cards checked for one hypothesis; the rest of its references are left unchecked.
MAX_CARDS = 6
MAX_TEXT_CHARS = 600
FILE = "claim_support.json"

OPTIONS = {
    "supports": "the evidence states a result that backs the claim",
    "partial": "the evidence backs only a part of the claim, or only indirectly",
    "unrelated": "the evidence does not bear on the claim, or contradicts it",
}
SAFE = "partial"
INSTRUCTIONS = "Does this evidence support the claim as stated?"


def _evidence(card: dict[str, Any]) -> dict[str, Any]:
    quotes = (card.get("quotes") or {}).get("findings") or []
    text = " ".join(str(q) for q in quotes) or str(card.get("findings") or card.get("method") or "")
    return {
        "paper": f"{card.get('title') or ''} ({card.get('year') or 'n.d.'})",
        "evidence": text[:MAX_TEXT_CHARS],
    }


def questions(
    hypothesis: dict[str, Any], cards: dict[str, dict[str, Any]]
) -> tuple[dict[str, Question], dict[str, Any]]:
    """(questions keyed ``support:<hyp_id>:<card_id>``, the shared state) for one hypothesis.
    References with no card are skipped (the hard rules already check that references exist)."""
    hid = str(hypothesis["id"])
    asked = [
        r for r in dict.fromkeys(map(str, hypothesis.get("evidence_refs") or [])) if r in cards
    ]
    asked = asked[:MAX_CARDS]
    claim = f"{hypothesis.get('statement') or ''}\nRationale: {hypothesis.get('rationale') or ''}"
    state = {
        "claim": claim.strip(),
        "evidence": {card_id: _evidence(cards[card_id]) for card_id in asked},
    }
    qs = {f"support:{hid}:{card_id}": Question(INSTRUCTIONS, OPTIONS, SAFE) for card_id in asked}
    return qs, state


async def check(
    ctx: RunContext, hypotheses: list[dict[str, Any]], cards: list[dict[str, Any]]
) -> dict[str, Any]:
    """Ask every hypothesis' questions. Returns ``{"pairs": [...]}``, one row per pair with the
    choice, the confidence and the source."""
    by_id = {str(c["card_id"]): c for c in cards}
    pairs: list[dict[str, Any]] = []
    for h in hypotheses:
        qs, state = questions(h, by_id)
        if not qs:
            continue
        answers = await decide(ctx, f"claim_support:{h['id']}", state, qs)
        for key, d in answers.items():
            _, hid, card_id = key.split(":", 2)
            pairs.append({
                "hypothesis_id": hid, "card_id": card_id, "choice": d.choice,
                "confidence": d.confidence, "source": d.source,
            })  # fmt: skip
    return {"pairs": pairs}


def apply(review: dict[str, Any], result: dict[str, Any]) -> list[str]:
    """Add the findings to ``review`` (and fix ``passed``). Returns the gap notes."""
    defaulted = 0
    for p in result["pairs"]:
        if p["source"] == "default":
            defaulted += 1
            continue
        if p["choice"] == "supports":
            continue
        unrelated = p["choice"] == "unrelated"
        review["findings"].append({
            "hypothesis_id": p["hypothesis_id"], "field": "evidence_refs",
            "severity": "major" if unrelated else "minor", "category": "evidence", "kind": "fix",
            "issue": f"Card {p['card_id']} "
            + (
                "does not support the claim of the hypothesis."
                if unrelated
                else "supports the claim only in part."
            ),
            "suggestion": "Cite a card that backs the claim, or keep the hypothesis as a "
            "conjecture and say so." if unrelated else None,
        })  # fmt: skip
    if any(f["severity"] == "blocking" for f in review["findings"]):
        review["passed"] = False
    return (
        [f"the claim-support check had no answer for {defaulted} cited card(s)"]
        if defaulted
        else []
    )


def support_labels(result: dict[str, Any], hypotheses: list[dict[str, Any]]) -> dict[str, str]:
    """One label per hypothesis from the answered pairs: ``supported`` (a card supports it),
    ``partial`` (a card backs part, none fully), ``conjectural`` (every answered card is
    unrelated) or ``unchecked`` (no answered pair: no cards checked, or only default answers)."""
    choices: dict[str, set[str]] = {str(h["id"]): set() for h in hypotheses}
    for p in result["pairs"]:
        if p["source"] != "default" and str(p["hypothesis_id"]) in choices:
            choices[str(p["hypothesis_id"])].add(p["choice"])
    return {
        hid: "supported"
        if "supports" in got
        else "partial"
        if "partial" in got
        else "conjectural"
        if got
        else "unchecked"
        for hid, got in choices.items()
    }
