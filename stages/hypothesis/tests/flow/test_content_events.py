"""Content events: what each stage found, streamed while the run works (``timeline.py``)."""

from __future__ import annotations

import json
from collections import Counter
from typing import Any

import pytest
from logos_contract.activity import validate_content

from logos_hypothesis import names, timeline
from logos_hypothesis.steps import ORDER
from tests.conftest import params
from tests.support import choose, open_gate, published

pytestmark = pytest.mark.slow

#: Kinds every run of the fixture produces (the rest depend on what the models say).
ALWAYS = {
    "scope.goal",
    "problem.subquestion",
    "topic.evaluated",
    "search.strategy",
    "search.query",
    "search.sources",
    "literature.batch",
    "literature.collected",
    "screen.criteria",
    "screen.scored",
    "screen.kept",
    "card.extracted",
    "synthesis.cluster",
    "synthesis.gap",
    "synthesis.ranked",
    "debate.turn",
    "hypothesis.drafted",
    "hypothesis.selected",
    "rule.checked",
    "map.node",
    "map.edge",
    "canvas.piece",
}


async def _events(h, run_id: str) -> list[dict[str, Any]]:
    """Every event of the run (the events route answers one page at a time)."""
    out: list[dict[str, Any]] = []
    while page := await h.events(run_id, after=out[-1]["source_seq"] if out else 0):
        out.extend(page)
    return out


def _primaries(h) -> list[dict[str, Any]]:
    return [json.loads(c) for m, c in h.platform.artifacts.values() if m.primary]


def _content(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [e for e in events if e["type"] in names.CONTENT]


def _kind(event: dict[str, Any]) -> str:
    return event["type"].split(".", 1)[1]


async def test_a_run_streams_every_kind_once_and_valid(make):
    h = await make()
    run_id = await h.create("auto")
    await published(h, run_id)
    events = await _events(h, run_id)
    content = _content(events)
    assert {_kind(e) for e in content} >= ALWAYS
    for e in content:
        assert e["class"] == "activity" and e["summary"]
        validate_content(e["type"], e["payload"])
    sent = Counter((e["payload"]["scope"], e["payload"]["key"], str(e["payload"])) for e in content)
    assert [item for item, n in sent.items() if n > 1] == []  # nothing is sent twice
    steps = {_kind(e): e["step_key"] for e in content}
    assert steps["scope.goal"] == "understand" and steps["literature.collected"] == "search"
    assert steps["screen.kept"] == "screen" and steps["card.extracted"] == "extract"
    assert steps["synthesis.gap"] == "synthesize" and steps["debate.turn"] == "hypothesize"
    assert steps["map.node"] == "verify"


async def test_cards_and_turns_arrive_as_they_are_made_not_at_the_end(make):
    h = await make()
    run_id = await h.create("auto")
    await published(h, run_id)
    events = await _events(h, run_id)
    # each card follows the progress event that announced it
    for i, e in enumerate(events):
        if e["type"] == names.PROGRESS and e["payload"].get("kind") == "card":
            card_id = e["payload"]["card_id"]
            nxt = events[i + 1]
            assert nxt["type"] == "hypothesis.card.extracted"
            assert nxt["payload"]["card"]["id"] == card_id
    order = [_kind(e) for e in _content(events)]
    assert order.index("search.query") < order.index("literature.batch")
    assert order.index("screen.scored") < order.index("screen.kept")
    assert order.index("card.extracted") < order.index("synthesis.cluster")
    last_turn = len(order) - 1 - order[::-1].index("debate.turn")
    assert last_turn < order.index("hypothesis.drafted")
    # the perspectives stream: the first turn is sent before the merge
    merge = next(
        i
        for i, e in enumerate(events)
        if e["type"] == names.PROGRESS and e["payload"].get("kind") == "merge"
    )
    first_turn = next(i for i, e in enumerate(events) if e["type"] == "hypothesis.debate.turn")
    assert first_turn < merge


async def test_content_leaves_the_results_unchanged(make, monkeypatch):
    h = await make()
    run_on = await h.create("auto")
    await published(h, run_on)
    (doc_on,) = _primaries(h)
    monkeypatch.setattr(timeline.Timeline, "_send", lambda self, stage, build: None)
    run_off = await h.create("auto", stage_run_id="sr-off")
    await published(h, run_off)
    assert _content(await _events(h, run_off)) == []

    def plain(doc: dict[str, Any]) -> list[Any]:
        # the time a search ran differs between two runs
        return [
            {
                k: {**v, "searched_at": None} if k == "novelty_log" else v
                for k, v in x.items()
                if k != "generated_at"
            }
            for x in doc["hypotheses"]
        ]

    _, doc_off = _primaries(h)  # in upload order: the run with content came first
    assert plain(doc_on) == plain(doc_off)
    on = [e["type"] for e in await _events(h, run_on) if e["class"] == "lifecycle"]
    assert on == [e["type"] for e in await _events(h, run_off) if e["class"] == "lifecycle"]


async def test_a_new_search_withdraws_the_old_one_and_sends_the_new(make):
    h = await make()
    run_id = await h.create("light")
    gate = await open_gate(h, run_id, "shortlist")
    await choose(h, run_id, gate, "reject", text="Look for benchmarks too")
    gate = await open_gate(h, run_id, "shortlist")
    await choose(h, run_id, gate, "approve")
    gate = await open_gate(h, run_id, "hypotheses")
    assert (await h.answer(run_id, gate["gate_id"])).status_code == 200
    await published(h, run_id)
    content = _content(await _events(h, run_id))
    resets = [e["payload"]["scope"] for e in content if _kind(e) == "content.reset"]
    assert {"stage-03", "stage-04", "stage-05"} <= set(resets)
    reset_at = next(i for i, e in enumerate(content) if _kind(e) == "content.reset")
    assert any(_kind(e) == "search.query" for e in content[reset_at:])  # sent again


async def test_a_reused_run_sends_the_content_of_the_steps_it_did_not_run(make):
    h = await make()
    first = await h.create("auto")
    await published(h, first)
    inputs = {"params": params(), "prior_engine_run_id": first}
    second = await h.create("auto", stage_run_id="sr-2", inputs=inputs)
    await published(h, second)
    content = _content(await _events(h, second))
    assert {_kind(e) for e in content} >= ALWAYS
    assert {e["step_key"] for e in content} <= set(ORDER)
