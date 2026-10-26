from __future__ import annotations

import json

from logos_hypothesis.documents import evidence_document
from tests.support import published, step_dir

ABSTRACT = "We study sleep using a controlled design and report effects on exam outcomes."
QUOTES = {"findings": ["report effects on exam outcomes"]}


def _card(**over) -> dict:
    base = {
        "card_id": "c1", "paper_id": "p1", "title": "Sleep", "year": 2020, "venue": None,
        "doi": None, "url": None, "data": None, "metrics": None,
        "findings": "Effects on exams", "limitations": None,
        "abstract": ABSTRACT, "quotes": QUOTES,
    }  # fmt: skip
    base.update(over)
    return base


def test_the_evidence_document_carries_each_card_abstract_and_quotes() -> None:
    doc = evidence_document([{"id": "h1", "evidence_refs": ["c1"]}], [_card()])
    [published_card] = doc["cards"]
    assert published_card["abstract"] == ABSTRACT
    assert published_card["quotes"] == QUOTES
    assert published_card["hypothesis_ids"] == ["h1"]


def test_a_card_from_an_earlier_attempt_without_abstract_publishes_none() -> None:
    old = _card()
    del old["abstract"], old["quotes"]
    doc = evidence_document([{"id": "h1", "evidence_refs": ["c1"]}], [old])
    [published_card] = doc["cards"]
    assert published_card["abstract"] is None and published_card["quotes"] == {}


async def test_an_extracted_card_keeps_the_abstract_of_its_paper(make) -> None:
    h = await make()
    run_id = await h.create("auto")
    await published(h, run_id)
    cards = [
        json.loads(p.read_text(encoding="utf-8"))
        for p in step_dir(h, run_id, "extract").glob("s06.cards__*.json")
        if "partial" not in p.name
    ]
    assert cards and all(c["abstract"] and c["abstract"].strip() for c in cards)
