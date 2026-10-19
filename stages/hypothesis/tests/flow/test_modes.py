"""The nine steps end to end through the real HTTP app, by interaction mode."""

from __future__ import annotations

import json

import pytest
from logos_contract import REVIEW_FINDINGS

from logos_hypothesis import names
from tests.support import choose, open_gate, primary, published

pytestmark = pytest.mark.slow

PUBLISHED = {names.HYPOTHESES, names.EVIDENCE, names.ARGUMENT_MAP, REVIEW_FINDINGS}


def _gates(h) -> list[str]:
    return [e.payload["gate_id"] for e in h.platform.of_type("run.gate_opened")]


def gate_id(h, key: str) -> str:
    return next(g for g in _gates(h) if g.rsplit("-", 1)[0] == key)


async def test_auto_publishes_its_artifacts_and_opens_no_gate(make):
    h = await make()
    run_id = await h.create("auto")
    state = await published(h, run_id)
    assert _gates(h) == []
    meta, doc = primary(h)
    assert meta.schema_id == names.HYPOTHESES and doc["hypotheses"]
    uploaded = [m.schema_id for m, _ in h.platform.artifacts.values()]
    assert set(uploaded) == PUBLISHED and uploaded[-1] == names.HYPOTHESES  # primary last
    steps = [e.step_key for e in h.platform.of_type("run.step_changed")]
    assert steps[0] == "understand" and steps[-1] == "lock"
    assert {"search", "screen", "extract", "synthesize", "hypothesize", "verify"} <= set(steps)
    # tokens by role go to the Platform, which prices them; the engine has no USD pause
    usage = h.platform.of_type("run.cost")[-1].payload["usage"]
    assert usage["stage"]["input_tokens"] > 0 and usage["review"]["input_tokens"] > 0
    assert state["failure"] is None
    (event,) = h.platform.of_type("run.published")
    ids = [x["id"] for x in doc["hypotheses"]]
    assert event.payload["selection"]["key"] == "hypothesis_ids"
    assert event.payload["selection"]["valid_ids"] == ids


async def test_light_opens_the_shortlist_gate_then_the_hypotheses_gate(make):
    h = await make()
    run_id = await h.create("light")
    gate = await open_gate(h, run_id, "shortlist")
    assert gate["kind"] == "question" and gate["step_key"] == "screen"
    papers = [ln.split(":")[0] for ln in gate["prompt"].splitlines()[1:] if ": " in ln]
    # the gates say which ids the Platform may accept
    assert gate["selection"] == {
        "key": "paper_ids",
        "noun_singular": "paper",
        "noun_plural": "papers",
        "valid_ids": papers,
    }
    assert {o["option_id"] for o in gate["options"]} == {"approve", "drop", "reject"}
    await choose(h, run_id, gate, "approve")
    gate = await open_gate(h, run_id, "hypotheses")
    assert gate["kind"] == "artifact_review" and gate["step_key"] == "verify"
    draft = h.platform.artifact(gate["artifact_ids"][0])
    assert draft[0].primary is False and draft[0].schema_id == names.HYPOTHESES
    assert gate["selection"] == {
        "key": "hypothesis_ids",
        "noun_singular": "hypothesis",
        "noun_plural": "hypotheses",
        "valid_ids": [x["id"] for x in json.loads(draft[1])["hypotheses"]],
    }
    assert (await h.answer(run_id, gate["gate_id"])).status_code == 200
    await published(h, run_id)
    assert _gates(h) == [gate_id(h, "shortlist"), gate_id(h, "hypotheses")]
    assert primary(h)[1]["hypotheses"]
