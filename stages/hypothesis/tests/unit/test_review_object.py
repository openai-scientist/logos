"""The object the Skeptic reads: the candidate hypotheses and the cards their trails cite."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

from logos_hypothesis import review


def _ws(candidates: list[dict[str, Any]] | None, cards: list[dict[str, Any]]) -> Any:
    stored = {"hypotheses": candidates, "cards": cards}
    return SimpleNamespace(get=lambda name: stored.get(name))


def test_a_trail_step_with_null_card_ids_cites_no_card():
    candidates = [{"id": "H1", "evidence_trail": [{"card_ids": None}, {}, {"card_ids": ["c1"]}]}]
    cards = [{"card_id": "c1"}, {"card_id": "c2"}]
    shown = review.reviewed(_ws(candidates, cards))
    assert shown is not None and shown["evidence_cards"] == [{"card_id": "c1"}]
    assert shown["candidates"] == candidates


def test_every_stored_candidate_is_shown_whether_or_not_it_will_be_selected():
    candidates = [
        {"id": "H1", "evidence_trail": [{"card_ids": ["c1"]}]},
        {"id": "H2", "evidence_trail": [{"card_ids": ["c2"]}]},
    ]
    shown = review.reviewed(_ws(candidates, [{"card_id": "c1"}, {"card_id": "c2"}]))
    assert shown is not None and [h["id"] for h in shown["candidates"]] == ["H1", "H2"]
    assert [c["card_id"] for c in shown["evidence_cards"]] == ["c1", "c2"]


def test_no_stored_candidate_means_nothing_to_review():
    assert review.reviewed(_ws(None, [])) is None
    assert review.reviewed(_ws([], [])) is None
