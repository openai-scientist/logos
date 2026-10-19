from __future__ import annotations

import json

from logos_hypothesis.science.knowledge_extract import _validate_card, salvage_card
from tests.fixtures import FixtureLLM
from tests.support import published, step_dir

ABSTRACT = "We study sleep using a controlled design and report effects on exam outcomes."


def card(**over) -> dict:
    base = {
        "problem": "Sleep and exams", "method": "Controlled design", "data": None,
        "metrics": None, "findings": "Effects on exams", "limitations": None,
        "quotes": {
            "problem": ["We study sleep using a controlled design"],
            "method": ["using a controlled design"],
            "findings": ["report effects on exam outcomes"],
        },
    }  # fmt: skip
    base.update(over)
    return base


def test_a_short_metrics_quote_is_dropped_and_the_field_becomes_null() -> None:
    data = card(metrics="AUC", quotes={**card()["quotes"], "metrics": ["AUC"]})
    f = _validate_card(data, ABSTRACT)
    assert f.ok and data["metrics"] is None and "metrics" not in data["quotes"]
    assert len(f.warnings) == 1 and "metrics set to null" in f.warnings[0]


def test_an_unverified_quote_is_removed_but_a_verified_one_keeps_the_field() -> None:
    quotes = {
        **card()["quotes"],
        "findings": ["report effects on exam outcomes", "made up words here ok"],
    }
    data = card(quotes=quotes)
    f = _validate_card(data, ABSTRACT)
    assert f.ok and data["findings"] == "Effects on exams"
    assert data["quotes"]["findings"] == ["report effects on exam outcomes"]
    assert "1 unverified quote(s) removed" in f.warnings[0]


def test_quotes_of_a_null_field_are_dropped() -> None:
    data = card(quotes={**card()["quotes"], "data": ["a controlled design"]})
    f = _validate_card(data, ABSTRACT)
    assert f.ok and "data" not in data["quotes"] and len(f.warnings) == 1


def test_a_core_field_without_a_verified_quote_is_not_salvaged() -> None:
    data = card(quotes={**card()["quotes"], "findings": ["words the abstract never had"]})
    assert salvage_card(data, ABSTRACT) == [] or data["findings"] == "Effects on exams"
    f = _validate_card(data, ABSTRACT)
    assert not f.ok and data["findings"] == "Effects on exams"
    assert any("word for word" in e for e in f.errors)


async def test_a_salvaged_card_costs_no_retry_and_shows_the_warning(make) -> None:
    def answer(info):
        base = FixtureLLM()._default_knowledge_extract(info)
        base["metrics"] = "AUC"
        base["quotes"]["metrics"] = ["AUC"]
        return base

    llm = FixtureLLM(overrides={"knowledge_extract": answer})
    h = await make(llm=llm)
    run_id = await h.create("auto")
    await published(h, run_id)
    cards = [
        json.loads(p.read_text(encoding="utf-8"))
        for p in step_dir(h, run_id, "extract").glob("s06.cards__*.json")
        if "partial" not in p.name
    ]
    assert cards and all(c["metrics"] is None and "metrics" not in c["quotes"] for c in cards)
    assert all("metrics set to null" in c["warnings"][0] for c in cards)
    # no retry: one model call per card
    assert len([c for c in llm.calls if c.key == "knowledge_extract"]) == len(cards)
