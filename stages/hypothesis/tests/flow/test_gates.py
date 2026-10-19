"""What the researcher can do at each gate, and what the engine does with the answer."""

from __future__ import annotations

import json

import pytest

from logos_hypothesis.pipeline import gates
from tests.support import choose, open_gate, output_json, primary, published

pytestmark = pytest.mark.slow


def _steps(h) -> list[str]:
    return [e.step_key for e in h.platform.of_type("run.step_changed")]


def _prompts(h, key: str) -> list[str]:
    return [c.user for c in h.llm.calls if c.key == key]


async def _to_shortlist(h, run_id):
    return await open_gate(h, run_id, "shortlist")


async def test_rejecting_the_shortlist_searches_again_with_the_previous_queries(make):
    h = await make()
    run_id = await h.create("light")
    gate = await _to_shortlist(h, run_id)
    searched = len(h.literature.calls)
    await choose(h, run_id, gate, "reject", text="Too many off-topic papers.")
    await open_gate(h, run_id, "shortlist")
    assert _steps(h).count("search") == 2 and len(h.literature.calls) > searched
    assert any("Too many off-topic papers." in p for p in _prompts(h, "search_strategy"))
    await h.cancel(run_id)


async def test_dropping_papers_removes_them_from_extraction_and_the_evidence(make):
    h = await make()
    run_id = await h.create("light")
    gate = await _to_shortlist(h, run_id)
    kept = [ln.split(":")[0] for ln in gate["prompt"].splitlines()[1:] if ": " in ln]
    dropped = kept[0]
    await choose(h, run_id, gate, "drop", params={"dropped": [dropped]})
    gate = await open_gate(h, run_id, "hypotheses")
    await h.answer(run_id, gate["gate_id"])
    await published(h, run_id)
    assert output_json(h, run_id, "screen", "decision.json")["dropped"] == [dropped]
    cards = [n.name for n in (h.runs_root / run_id).rglob("s06.cards__*.json")]
    assert cards and not any(dropped in n for n in cards)
    assert dropped not in json.dumps(primary(h)[1])


async def test_a_comment_sends_the_set_back_to_critique_and_the_gate_reopens(make):
    h = await make()
    run_id = await h.create("light")
    await choose(h, run_id, await _to_shortlist(h, run_id), "approve")
    gate = await open_gate(h, run_id, "hypotheses")
    body = {
        "action": "comment",
        "text": "H1 is not falsifiable as written.",
        "findings": [
            {
                "finding_id": "f1",
                "anchor": {"locator": "hypotheses/0"},
                "severity": "major",
                "author": "researcher",
                "issue": "No measurable prediction.",
                "suggestion": "State the expected direction and size.",
            }
        ],
    }
    response = await h.answer(run_id, gate["gate_id"], **body)
    assert response.status_code == 200, response.text
    again = await open_gate(h, run_id, "hypotheses")
    assert again["gate_id"] != gate["gate_id"] and _steps(h).count("critique") == 2
    assert any("No measurable prediction." in p for p in _prompts(h, "hypothesis_gen"))
    assert (await h.answer(run_id, again["gate_id"])).status_code == 200
    await published(h, run_id)


async def test_approving_with_a_drop_leaves_the_hypothesis_out_of_the_published_set(make):
    h = await make()
    run_id = await h.create("light")
    await choose(h, run_id, await _to_shortlist(h, run_id), "approve")
    gate = await open_gate(h, run_id, "hypotheses")
    draft = json.loads(h.platform.artifact(gate["artifact_ids"][0])[1])
    ids = [x["id"] for x in draft["hypotheses"]]
    assert len(ids) >= 2
    await h.answer(run_id, gate["gate_id"], params={"dropped": [ids[0]]})
    await published(h, run_id)
    final = primary(h)[1]
    assert ids[0] not in [x["id"] for x in final["hypotheses"]]
    assert final["human_review"]["dropped"] == [ids[0]]


def test_the_gate_prompts_name_what_the_researcher_can_do():
    assert "drop" in gates.SCREEN_PROMPT.lower() and "params.dropped" in gates.HYPOTHESES_PROMPT
