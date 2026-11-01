"""The independent review of the selected hypotheses: the Skeptic reads the hypothesis set next
to the evidence cards it cites, and code confirms each finding by its quote."""

from __future__ import annotations

from typing import Any

from logos_engine.harness import Workspace, object_guard

from logos_hypothesis.handoff import build_hypothesis_set, cards_with_support

OBJECT = "hypothesis_set"
#: The most characters of the object the reviewer is shown.
MAX_CHARS = 60_000
DUTY = (
    "Check each hypothesis against the evidence cards it cites (abstract-level quotes and "
    "effects): a hypothesis stronger than its cards support; a falsification zone that no "
    "result could fall outside of, so the hypothesis cannot fail; a confounder that the cards "
    "name but the hypothesis leaves out; causal words (causes, raises, leads to) for a claim "
    "type that is an association; a hypothesis that rests on an effect whose quote_support "
    "verdict is partial or no (its quote may not say what the card says)."
)


def reviewed(ws: Workspace) -> dict[str, Any] | None:
    """The selected hypotheses and the cards their evidence trails cite; ``None`` while no valid
    selection exists."""
    selected = build_hypothesis_set(ws)
    if selected is None:
        return None
    entries = selected.model_dump(mode="json")["hypotheses"]
    cited = {c for e in entries for step in e["evidence_trail"] for c in step.get("card_ids") or []}
    cards = [c for c in cards_with_support(ws) if c["card_id"] in cited]
    return {"hypotheses": entries, "evidence_cards": cards}


SKEPTIC = object_guard(
    "the Skeptic",
    {"overclaim", "testability", "confounding", "evidence_fit"},
    DUTY,
    reviewed,
    object_name=OBJECT,
    max_chars=MAX_CHARS,
)
