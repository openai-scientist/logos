"""The sample engine end to end through the HTTP app and a FakePlatform."""

from collections import Counter

from logos_engine.testing import SampleHooks
from logos_engine.testing.harness import MODEL_KEY


async def _published(h, run_id):
    state = await h.wait_phase(run_id, "published")
    await h.wait_delivered(run_id)
    return state


def _primary(h):
    found = [(m, c) for m, c in h.platform.artifacts.values() if m.primary]
    assert len(found) == 1
    return found[0]


async def test_auto_runs_to_the_end_without_a_mid_gate(make):
    h = await make()
    run_id = await h.create("auto")
    await _published(h, run_id)
    types = h.platform.types()
    assert "run.gate_opened" not in types
    assert types[0] == "run.phase_changed" and types[-1] == "run.published"
    assert [e.source_seq for e in h.platform.events] == list(range(1, len(types) + 1))
    meta, content = _primary(h)
    assert meta.schema_id == "sample.report/v1" and content == b"ok [narrow]"
    assert meta.metadata["review_complete"] is True
    published = h.platform.of_type("run.published")[0]
    assert published.payload["selection"]["valid_ids"] == ["final"]  # from final_selection
    assert published.payload["artifact_id"] in h.platform.artifacts
    # the secondary output went up first, the primary last
    assert [m.primary for m, _ in h.platform.artifacts.values()] == [False, True]
    cost = h.platform.of_type("run.cost")[-1].payload["usage"]
    assert cost["stage"] == {"input_tokens": 10, "output_tokens": 5, "cached_tokens": 0}
    assert cost["review"] == {"input_tokens": 10, "output_tokens": 5, "cached_tokens": 0}


async def test_light_opens_the_review_gate_and_approve_continues(make):
    hooks = SampleHooks()
    h = await make(hooks=hooks)
    run_id = await h.create("light")
    state = await h.wait_phase(run_id, "awaiting_researcher")
    gate = state["open_gate"]
    assert state["waiting_input"] and gate["kind"] == "artifact_review"
    draft = h.platform.artifact(gate["artifact_ids"][0])
    assert draft[0].primary is False and draft[1] == b"ok [narrow]"
    assert hooks.calls["review"] == 0  # nothing runs past the gate
    assert gate["selection"] == {  # the gate says what may be picked; the Platform never reads it
        "key": "section_ids",
        "noun_singular": "section",
        "noun_plural": "sections",
        "valid_ids": ["intro", "results"],
    }
    wrong = await h.answer(run_id, "nope")
    assert wrong.status_code == 409 and wrong.json()["code"] == "GATE_NOT_OPEN"
    bad = await h.answer(run_id, gate["gate_id"], action="answer", option_id="x")
    assert bad.status_code == 422 and bad.json()["code"] == "GATE_ACTION_INVALID"
    ok = await h.answer(run_id, gate["gate_id"])
    assert ok.status_code == 200 and ok.json()["waiting_input"] is False
    again = await h.answer(run_id, gate["gate_id"])  # a retry of the same answer is a success
    assert again.status_code == 200
    other = await h.answer(run_id, gate["gate_id"], params={"section_ids": ["intro"]})
    assert other.status_code == 409 and other.json()["code"] == "GATE_NOT_OPEN"
    await _published(h, run_id)
    assert h.platform.types().count("run.gate_opened") == 1
    assert h.platform.types().count("run.gate_closed") == 1
    assert hooks.calls == Counter(collect=1, write=1, review=1)


async def test_exhausted_loops_publish_with_review_complete_false(make):
    hooks = SampleHooks()
    h = await make(hooks=hooks, replies={"review": ["FAIL: still weak"]})
    run_id = await h.create("auto")
    await _published(h, run_id)
    assert hooks.calls["write"] == 2 and hooks.calls["review"] == 2  # max_loops=1
    meta, _ = _primary(h)
    assert meta.metadata["review_complete"] is False
    assert any("revision loop review->write" in gap for gap in meta.metadata["gaps"])
    assert "run.failed" not in h.platform.types()


async def test_stage_cap_publishes_incomplete(make):
    hooks = SampleHooks()
    h = await make(hooks=hooks, token_cap=5)
    run_id = await h.create("auto")
    await _published(h, run_id)
    assert hooks.calls["review"] == 0
    meta, content = _primary(h)
    assert content == b"ok [narrow]" and meta.metadata["review_complete"] is False
    assert any("token cap" in gap for gap in meta.metadata["gaps"])


async def test_run_budget_exhausted_pauses_budget(make):
    hooks = SampleHooks()
    h = await make(hooks=hooks)
    run_id = await h.create("auto", token_budget=15)  # `write` spends all 15
    state = await h.wait_phase(run_id, "paused")
    assert state["pause_reason"] == "budget"
    assert hooks.calls["review"] == 0
    assert "run.failed" not in h.platform.types() and "run.published" not in h.platform.types()
    assert h.platform.of_type("run.cost")[-1].payload["usage"]["stage"]["output_tokens"] == 5


async def test_resume_with_a_raised_budget_continues(make):
    hooks = SampleHooks()
    h = await make(hooks=hooks)
    run_id = await h.create("auto", token_budget=15)
    await h.wait_phase(run_id, "paused")
    assert hooks.calls["write"] == 1
    raised = await h.resume(run_id, {"token_budget": 100})
    assert raised.status_code == 200
    await _published(h, run_id)
    assert hooks.calls["write"] == 1 and hooks.calls["review"] == 1  # the journal was kept
    usage = h.platform.of_type("run.cost")[-1].payload["usage"]
    assert (
        usage["stage"]["input_tokens"] + usage["review"]["input_tokens"] == 20
    )  # not charged twice


async def test_keys_never_reach_the_disk(make):
    h = await make()
    run_id = await h.create("auto")
    await _published(h, run_id)
    for path in (h.runs_root / run_id).rglob("*"):
        if path.is_file():
            data = path.read_bytes()
            assert MODEL_KEY.encode() not in data and b"ts-secret-456" not in data
