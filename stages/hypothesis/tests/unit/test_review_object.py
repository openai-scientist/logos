"""The object the Skeptic reads: the selected hypotheses and the cards their trails cite."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from logos_hypothesis import review


class _Set:
    def __init__(self, trail: list[dict[str, Any]]) -> None:
        self._trail = trail

    def model_dump(self, mode: str) -> dict[str, Any]:
        return {"hypotheses": [{"statement": "s", "evidence_trail": self._trail}]}


def _ws(cards: list[dict[str, Any]]) -> Any:
    return SimpleNamespace(get=lambda name: cards if name == "cards" else None)


def test_a_trail_step_with_null_card_ids_cites_no_card(monkeypatch: pytest.MonkeyPatch):
    trail = [{"card_ids": None}, {}, {"card_ids": ["c1"]}]
    monkeypatch.setattr(review, "build_hypothesis_set", lambda ws: _Set(trail))
    cards = [{"card_id": "c1"}, {"card_id": "c2"}]
    shown = review.reviewed(_ws(cards))
    assert shown is not None and shown["evidence_cards"] == [{"card_id": "c1"}]


def test_no_valid_selection_means_nothing_to_review(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(review, "build_hypothesis_set", lambda ws: None)
    assert review.reviewed(_ws([])) is None
