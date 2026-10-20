"""The claim-support check in Critique & Refine: findings, notes, gaps, the setting and the cap."""

from __future__ import annotations

import pytest
from logos_engine import Decision

from logos_hypothesis import names
from logos_hypothesis.science import claim_support
from tests.support import output, output_json, published

pytestmark = pytest.mark.slow


def _fake(choice_of, source="llm", calls=None):
    async def decide(ctx, name, state, questions, **kwargs):
        if calls is not None:
            calls.append((name, state, questions))
        return {key: Decision(choice_of(key), {}, 0.9, source) for key in questions}

    return decide


async def _run(make, monkeypatch, decide, **settings):
    monkeypatch.setattr(claim_support, "decide", decide)
    h = await make(**settings)
    run_id = await h.create("auto")
    await published(h, run_id)
    return h, run_id


def _evidence_findings(h):
    return [
        e.payload
        for e in h.platform.of_type(names.REVIEW_FINDING)
        if e.payload["field"] == "evidence_refs"
    ]


async def test_an_unrelated_card_is_a_major_finding_and_partial_a_note(make, monkeypatch):
    calls: list = []
    first: dict = {}

    def choice(key):  # only the very first pair is unrelated
        first.setdefault("key", key)
        return "unrelated" if key == first["key"] else "partial"

    h, run_id = await _run(make, monkeypatch, _fake(choice, calls=calls))
    _, hid, card_id = first["key"].split(":", 2)
    mine = _evidence_findings(h)
    major = [f for f in mine if f["severity"] == "major"]
    assert len(major) == 1 and major[0]["hypothesis_id"] == hid
    assert card_id in major[0]["issue"] and major[0]["category"] == "evidence"
    assert [f for f in mine if f["severity"] == "minor"]
    assert not [f for f in mine if f["severity"] == "blocking"]
    assert len(calls) == 3  # not blocking: no revision, each hypothesis checked once
    record = output_json(h, run_id, "critique", "s08.claim_support.json")
    assert record["pairs"] and all(
        set(p) >= {"hypothesis_id", "card_id", "choice", "confidence", "source"}
        for p in record["pairs"]
    )
    assert all(k.startswith("support:") for _, _, qs in calls for k in qs)
    # the label is recorded with each hypothesis, in the file and in the Markdown
    doc = output_json(h, run_id, "critique", "s08.hypotheses.json")
    labels = {x["id"]: x["evidence_support"] for x in doc["hypotheses"]}
    assert labels[hid] == "partial" or labels[hid] == "conjectural"
    assert set(labels.values()) <= {"supported", "partial", "conjectural", "unchecked"}
    markdown = output(h, run_id, "critique", "s08.hypotheses.md").decode()
    assert f"**Evidence support:** {labels[hid]}" in markdown


async def test_supports_adds_no_finding(make, monkeypatch):
    h, run_id = await _run(make, monkeypatch, _fake(lambda key: "supports"))
    record = output_json(h, run_id, "critique", "s08.claim_support.json")
    assert record["pairs"] and not _evidence_findings(h)


async def test_a_default_answer_is_a_gap_never_a_finding(make, monkeypatch):
    h, run_id = await _run(make, monkeypatch, _fake(lambda key: "unrelated", source="default"))
    record = output_json(h, run_id, "critique", "s08.claim_support.json")
    assert {p["source"] for p in record["pairs"]} == {"default"}
    assert not _evidence_findings(h)


async def test_the_setting_off_makes_no_call(make, monkeypatch):
    calls: list = []
    await _run(
        make, monkeypatch, _fake(lambda key: "unrelated", calls=calls), claim_support_check=False
    )
    assert calls == []


def test_at_most_six_cards_are_asked_for_one_hypothesis():
    cards = {f"c{n}": {"card_id": f"c{n}", "title": "T", "year": 2020} for n in range(9)}
    hyp = {"id": "H1", "statement": "s", "rationale": "r", "evidence_refs": list(cards) + ["c0"]}
    qs, state = claim_support.questions(hyp, cards)
    assert list(qs) == [f"support:H1:c{n}" for n in range(6)] and len(state["evidence"]) == 6
    assert all(q.safe == "partial" for q in qs.values())
