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


def test_a_hypothesis_that_cites_no_card_is_read_against_the_cards_of_its_cell():
    candidates = [
        {
            "id": "H1",
            "exposure": "work",
            "outcome": "pay",
            "evidence_trail": [{"card_ids": []}],
        },
        {
            "id": "H2",
            "exposure": "age",
            "outcome": "pay",
            "evidence_trail": [{"card_ids": ["z"]}],
        },
    ]
    cells = [
        {"exposure": "work", "outcome": "pay", "card_ids": ["a"]},
        {"exposure": "size", "outcome": "pay", "card_ids": ["other"]},
    ]
    stored = {
        "hypotheses": candidates,
        "evidence_map": {"cells": cells},
        "cards": [{"card_id": "a"}, {"card_id": "other"}, {"card_id": "z"}],
    }
    shown = review.reviewed(SimpleNamespace(get=stored.get))
    # the cited card comes first, and the card of a cell no candidate is on stays out (control)
    assert [c["card_id"] for c in shown["evidence_cards"]] == ["z", "a"]


def test_no_stored_candidate_means_nothing_to_review():
    assert review.reviewed(_ws(None, [])) is None
    assert review.reviewed(_ws([], [])) is None


def test_the_reviewer_can_read_every_card_and_the_abstract_behind_it():
    stored = {
        "cards": [
            {"card_id": "c1", "record_id": "r1"},
            {"card_id": "c2", "record_id": "r2"},
        ],
        "quote_support": [{"card_id": "c1", "verdict": "partial"}],
        "records": [
            {"record_id": "r1", "title": "T1", "abstract": "A1", "year": 2020, "doi": "d1"},
            {"record_id": "r2", "title": "T2", "abstract": "A2", "year": 2021, "doi": "d2"},
        ],
    }
    ws = SimpleNamespace(get=lambda name: stored.get(name))
    readable = review.readable(ws)
    assert set(readable) == {"cards", "papers"}
    assert readable["cards"]["c1"]["quote_support"] == {"verdict": "partial"}
    assert readable["papers"]["c2"] == {"title": "T2", "abstract": "A2", "year": 2021, "doi": "d2"}
    assert "release_answers" not in readable and "unseal" not in readable
