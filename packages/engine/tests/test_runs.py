"""The sample engine end to end through the HTTP app and a FakePlatform."""

import asyncio
import json
from collections import Counter
from dataclasses import replace

from logos_contract.artifacts import SIGNALS_FILE

from logos_engine.testing import EngineHarness, FakeLLMFactory, SampleHooks, sample_spec
from logos_engine.testing.backoff import Backoff
from logos_engine.testing.harness import MODEL_KEY


async def _published(h, run_id):
    state = await h.wait_phase(run_id, "published")
    await h.wait_delivered(run_id)
    return state


def _primary(h):
    found = [(m, c) for m, c in h.platform.artifacts.values() if m.primary]
    assert len(found) == 1
    return found[0]


async def _next_gate(h, run_id, previous_gate_id, timeout=5.0):
    pause = Backoff()
    async with asyncio.timeout(timeout):
        while True:
            gate = (await h.state(run_id))["open_gate"]
            if gate and gate["gate_id"] != previous_gate_id:
                return gate
            await pause()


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


async def test_assumption_is_recorded_and_published(make):
    h = await make()
    run_id = await h.create("auto")
    await _published(h, run_id)
    saved = json.loads((h.runs_root / run_id / "assumptions.json").read_text())
    assert saved[0]["default"] == "narrow" and saved[0]["step"] == "collect"
    assert _primary(h)[0].metadata["assumptions"][0]["question"].startswith("Which scope")
    assert h.platform.of_type("sample.assumption")
    assert _primary(h)[0].metadata["signals"] == []


async def test_signals_written_by_a_step_ride_in_the_primary_metadata(tmp_path):
    spec = sample_spec()
    (collect, *rest) = spec.steps

    def collect_and_signal(ctx):
        ctx.write(SIGNALS_FILE, [{"kind": "split_lost", "id": "sig-1"}])
        return collect.run(ctx)

    spec = replace(spec, steps=[replace(collect, run=collect_and_signal), *rest])
    h = await EngineHarness(
        spec, tmp_path / "runs", client_factory=FakeLLMFactory({"review": ["PASS"]})
    ).start()
    try:
        run_id = await h.create("auto")
        await _published(h, run_id)
        assert _primary(h)[0].metadata["signals"] == [{"kind": "split_lost", "id": "sig-1"}]
    finally:
        await h.stop()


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
    await _published(h, run_id)
    assert h.platform.types().count("run.gate_opened") == 1
    assert h.platform.types().count("run.gate_closed") == 1
    assert hooks.calls == Counter(collect=1, write=1, review=1)


async def test_comment_at_the_gate_sends_the_step_back(make):
    hooks = SampleHooks()
    h = await make(hooks=hooks)
    run_id = await h.create("light")
    first = (await h.wait_phase(run_id, "awaiting_researcher"))["open_gate"]
    finding = {
        "finding_id": "f1",
        "anchor": {"locator": "intro"},
        "severity": "major",
        "issue": "too thin",
        "author": "researcher",
    }
    sent = await h.answer(run_id, first["gate_id"], action="comment", findings=[finding])
    assert sent.status_code == 200, sent.text
    second = await _next_gate(h, run_id, first["gate_id"])  # the rerun opens a second gate
    await h.answer(run_id, second["gate_id"])
    await _published(h, run_id)
    assert hooks.calls["write"] == 2 and hooks.calls["collect"] == 1
    archived = h.runs_root / run_id / "attempts" / "1" / "steps" / "02-write" / "report.md"
    assert archived.is_file()


async def test_back_edge_archives_the_attempt_and_reruns(make):
    hooks = SampleHooks()
    h = await make(hooks=hooks, replies={"review": ["FAIL: weak", "PASS"]})
    run_id = await h.create("auto")
    await _published(h, run_id)
    assert hooks.calls == Counter(collect=1, write=2, review=2)
    run_dir = h.runs_root / run_id
    assert (run_dir / "attempts" / "1" / "steps" / "02-write" / "report.md").is_file()
    assert json.loads((run_dir / "run.json").read_text())["attempt"] == 2
    prompts = [p for role, p in h.factory.calls if role == "stage"]
    assert "fixes: FAIL: weak" in prompts[1] and "fixes" not in prompts[0]
    assert _primary(h)[0].metadata["review_complete"] is True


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


async def test_input_artifacts_are_downloaded_for_the_steps(make):
    h = await make()
    ref = h.platform.add_input("sample.brief/v1", b"hello brief")
    run_id = await h.create("auto", inputs={"artifacts": [ref]})
    await _published(h, run_id)
    notes = next(c for m, c in h.platform.artifacts.values() if m.schema_id == "sample.notes/v1")
    assert json.loads(notes)["brief"] == "hello brief"


async def test_history_is_downloaded_apart_from_the_inputs(make):
    h = await make()
    brief = h.platform.add_input("sample.brief/v1", b"hello brief", "in-1")
    old = h.platform.add_input("sample.brief/v1", b"old plan", "old-1")
    older = h.platform.add_input("sample.brief/v1", b"older plan", "old-2")
    run_id = await h.create("auto", inputs={"artifacts": [brief], "history": [old, older]})
    await _published(h, run_id)
    notes = next(c for m, c in h.platform.artifacts.values() if m.schema_id == "sample.notes/v1")
    assert json.loads(notes)["brief"] == "hello brief"  # history never mixes with the inputs
    folder = h.runs_root / run_id / "inputs" / "history"
    assert sorted(p.read_bytes() for p in folder.iterdir()) == [b"old plan", b"older plan"]


async def test_keys_never_reach_the_disk(make):
    h = await make()
    run_id = await h.create("auto")
    await _published(h, run_id)
    for path in (h.runs_root / run_id).rglob("*"):
        if path.is_file():
            data = path.read_bytes()
            assert MODEL_KEY.encode() not in data and b"ts-secret-456" not in data


def _with_review_gate(hooks, when=None):
    spec = sample_spec(hooks)
    first = spec.gates[0]
    gate = replace(first, key="review_gate", after_step="review", selection=None, when=when)
    return replace(spec, gates=[first, gate])


async def _answer_gates(h, run_id, count):
    gate_ids = []
    previous = None
    for _ in range(count):
        gate = await _next_gate(h, run_id, previous)
        gate_ids.append(gate["gate_id"])
        previous = gate["gate_id"]
        await h.answer(run_id, gate["gate_id"])
    return gate_ids


async def test_no_gate_opens_on_a_pass_that_takes_a_back_edge(tmp_path):
    hooks = SampleHooks()
    factory = FakeLLMFactory({"review": ["FAIL: weak", "PASS"]})
    h = EngineHarness(_with_review_gate(hooks), tmp_path / "runs", client_factory=factory)
    await h.start()
    try:
        run_id = await h.create("light")
        # write gate (attempt 1), review FAILS -> no review gate; write gate (attempt 2),
        # review PASSES -> review gate
        gate_ids = await _answer_gates(h, run_id, 3)
        await _published(h, run_id)
        assert [g.split("-")[0] for g in gate_ids] == ["report_review"] * 2 + ["review_gate"]
        assert h.platform.types().count("run.gate_opened") == 3
        assert hooks.calls == Counter(collect=1, write=2, review=2)
    finally:
        await h.stop()


async def test_gate_when_false_skips_the_gate(tmp_path):
    hooks = SampleHooks()
    factory = FakeLLMFactory({"review": ["PASS"]})
    spec = _with_review_gate(hooks, when=lambda ctx: False)
    h = EngineHarness(spec, tmp_path / "runs", client_factory=factory)
    await h.start()
    try:
        run_id = await h.create("light")
        await _answer_gates(h, run_id, 1)
        await _published(h, run_id)
        assert h.platform.types().count("run.gate_opened") == 1
    finally:
        await h.stop()
