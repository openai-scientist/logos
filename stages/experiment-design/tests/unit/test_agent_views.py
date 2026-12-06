"""What the agent of the stage reads of the research ledger an earlier stage carried."""

import json

from logos_engine.harness import Actor
from logos_engine.harness.loop import _builtins, _ReadArgs

from logos_experiment_design.engine import harness_spec
from tests.support import world

LINE = {
    "id": "request:hypothesis:Q1",
    "kind": "open_question",
    "subject": "request:Q1",
    "value": None,
    "source": "student",
    "state": "none",
    "by": "researcher",
    "at": "2026-11-20",
    "quote": "check the pay gap by tenure",
    "stage": "hypothesis",
    "request_state": "open",
}


def test_the_agent_reads_the_research_ledger_as_the_earlier_stage_carried_it(tmp_path):
    ctx, ws = world.world(tmp_path)
    ws.put("research_ledger", [LINE], Actor.code)
    read = next(t for t in _builtins(harness_spec(), ws, []) if t.name == "read_object")
    shown = read.run(ctx, _ReadArgs(name="research_ledger"))
    assert json.loads(shown["value"]) == [LINE]
    cards = [{"card_id": "card-p-1", "title": "Alpha", "year": 2020, "effects": []}]
    ws.put("evidence_cards", cards, Actor.code)
    seen = read.run(ctx, _ReadArgs(name="evidence_cards"))
    assert json.loads(seen["value"]) == cards
    # positive control: an object the stage lists no view for is refused
    ws.put("unlisted_record", {"x": 1}, Actor.code)
    refused = read.run(ctx, _ReadArgs(name="unlisted_record"))
    assert "value" not in refused and "research_ledger" in refused["objects"]
