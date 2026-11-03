"""A rerun starts from the finished steps of the prior run (``inputs.prior_engine_run_id``)."""

import shutil
from collections import Counter

from logos_contract import GateKind, InteractionMode, Phase

from logos_engine import EngineSpec, GateSpec, Step, StepResult
from logos_engine.testing import EngineHarness
from logos_engine.testing.harness import keys

KEYS = ["s1", "s2", "s3", "s4"]


def _spec(calls: Counter, *, fail_s3: list[bool], loop_s3: list[bool] | None = None, **extra):
    """Four steps. ``s3`` fails or loops back to ``s2`` as the lists say, one entry per call."""

    def make(key: str, previous: str | None):
        def run(ctx):
            calls[key] += 1
            if previous is not None:
                ctx.read_text(previous, f"{previous}.txt")
            if key == "s3":
                if fail_s3 and fail_s3.pop(0):
                    raise RuntimeError("s3 broke")
                if loop_s3 and loop_s3.pop(0):
                    return StepResult(outputs={"s3.txt": "x"}, next="s2")
            outputs = {f"{key}.txt": f"{key} output"}
            return StepResult(outputs={**outputs, **({"out.md": "done"} if key == "s4" else {})})

        return run

    steps = [
        Step(k, k, Phase.drafting, make(k, KEYS[i - 1] if i else None)) for i, k in enumerate(KEYS)
    ]
    return EngineSpec(
        engine_key="boom",
        version="1",
        steps=steps,
        primary_artifact="out.md",
        output_schemas={"out.md": "boom.out/v1", **{f"{k}.txt": f"boom.{k}/v1" for k in KEYS}},
        edges={"s3": ["s2"]},
        max_loops={("s3", "s2"): 1},
        reuses_prior_run=True,
        **extra,
    )


def _prior(run_id: str) -> dict:
    return {"inputs": {"prior_engine_run_id": run_id}}


async def test_rerun_runs_only_the_unfinished_steps_and_emits_the_event(tmp_path):
    calls: Counter = Counter()
    async with EngineHarness(_spec(calls, fail_s3=[True, False]), tmp_path / "runs") as h:
        first = await h.create("auto", stage_run_id="sr-1")
        await h.wait_phase(first, "failed")
        assert calls == {"s1": 1, "s2": 1, "s3": 1}
        second = await h.create("auto", stage_run_id="sr-2", **_prior(first))
        await h.wait_phase(second, "published")
        await h.wait_delivered(second)
        reused = [e for e in await h.events(second) if e["type"] == "boom.run_reused"]
        record = h.manager.runs[second].store.record
    assert calls == {"s1": 1, "s2": 1, "s3": 2, "s4": 1}
    assert len(reused) == 1
    assert reused[0]["payload"] == {"prior_engine_run_id": first, "steps": ["s1", "s2"]}
    assert record.uploaded and record.gaps == []


async def test_a_rerun_over_a_deleted_prior_run_starts_from_the_first_step(tmp_path):
    calls: Counter = Counter()
    async with EngineHarness(_spec(calls, fail_s3=[True, False]), tmp_path / "runs") as h:
        first = await h.create("auto", stage_run_id="sr-1")
        await h.wait_phase(first, "failed")
        deleted = await h.client.delete(f"/runs/{first}", headers=h.headers)
        assert deleted.status_code == 200
        second = await h.create("auto", stage_run_id="sr-2", **_prior(first))
        await h.wait_phase(second, "published")
        await h.wait_delivered(second)
        assert [e for e in await h.events(second) if e["type"] == "boom.run_reused"] == []
    assert calls == {"s1": 2, "s2": 2, "s3": 2, "s4": 1}


async def test_failed_step_keeps_no_partial_state(tmp_path):
    calls: Counter = Counter()
    async with EngineHarness(_spec(calls, fail_s3=[True, False]), tmp_path / "runs") as h:
        first = await h.create("auto", stage_run_id="sr-1")
        await h.wait_phase(first, "failed")
        stale = h.manager.runs[first].store.step_dir("s3")
        stale.mkdir(parents=True, exist_ok=True)
        (stale / "asked.json").write_text("[]")
        (stale / "agent-x.json").write_text("[]")
        done = h.manager.runs[first].store.step_dir("s2")
        (done / "asked.json").write_text("[]")
        second = await h.create("auto", stage_run_id="sr-2", **_prior(first))
        await h.wait_phase(second, "published")
        copied = h.manager.runs[second].store.step_dir("s2")
        assert (copied / "s2.txt").is_file()
        assert not (copied / "asked.json").exists()


async def test_different_inputs_copy_nothing(tmp_path):
    calls: Counter = Counter()
    async with EngineHarness(_spec(calls, fail_s3=[True, False]), tmp_path / "runs") as h:
        first = await h.create("auto", stage_run_id="sr-1")
        await h.wait_phase(first, "failed")
        body = {"inputs": {"prior_engine_run_id": first, "params": {"feedback": "change it"}}}
        second = await h.create("auto", stage_run_id="sr-2", **body)
        await h.wait_phase(second, "published")
        await h.wait_delivered(second)
        events = await h.events(second)
        assert [e for e in events if e["type"] == "boom.run_reused"] == []
    assert calls == {"s1": 2, "s2": 2, "s3": 2, "s4": 1}


async def test_an_engine_that_did_not_opt_in_copies_nothing(tmp_path):
    calls: Counter = Counter()
    spec = _spec(calls, fail_s3=[True, False])
    spec.reuses_prior_run = False
    async with EngineHarness(spec, tmp_path / "runs") as h:
        first = await h.create("auto", stage_run_id="sr-1")
        await h.wait_phase(first, "failed")
        second = await h.create("auto", stage_run_id="sr-2", **_prior(first))
        await h.wait_phase(second, "published")
    assert calls["s1"] == 2


async def test_unknown_prior_run_starts_fresh(tmp_path):
    calls: Counter = Counter()
    async with EngineHarness(_spec(calls, fail_s3=[]), tmp_path / "runs") as h:
        for prior in ("run-doesnotexist", "../escape"):
            run_id = await h.create("auto", stage_run_id=f"sr-{prior[-3:]}", **_prior(prior))
            await h.wait_phase(run_id, "published")
    assert calls["s1"] == 2


async def test_gate_answered_in_the_prior_run_is_not_opened_again(tmp_path):
    calls: Counter = Counter()
    gate = GateSpec(
        key="s1_review",
        kind=GateKind.artifact_review,
        after_step="s1",
        modes=frozenset({InteractionMode.light}),
        payload=lambda ctx: ("Is s1 fine?", ["s1.txt"]),
        apply=lambda ctx, answer: None,
    )
    spec = _spec(calls, fail_s3=[True, False], gates=[gate])
    async with EngineHarness(spec, tmp_path / "runs") as h:
        first = await h.create("light", stage_run_id="sr-1")
        opened = await h.wait_phase(first, "awaiting_researcher")
        answer = await h.answer(first, opened["open_gate"]["gate_id"])
        assert answer.status_code == 200, answer.text
        await h.wait_phase(first, "failed")
        second = await h.create("light", stage_run_id="sr-2", **_prior(first))
        await h.wait_phase(second, "published")
        await h.wait_delivered(second)
        opened_in_second = [e for e in await h.events(second) if e["type"] == "run.gate_opened"]
    assert opened_in_second == []
    assert calls == {"s1": 1, "s2": 1, "s3": 2, "s4": 1}


async def test_back_edge_passes_carry_over(tmp_path):
    calls: Counter = Counter()
    # s3: loops back to s2 (pass 1 of 1), fails on its next call, then asks for a second loop.
    spec = _spec(calls, fail_s3=[False, True, False], loop_s3=[True, False, True])
    async with EngineHarness(spec, tmp_path / "runs") as h:
        first = await h.create("auto", stage_run_id="sr-1")
        await h.wait_phase(first, "failed")
        before = h.manager.runs[first].store.record
        assert (before.loops, before.attempt) == ({"s3->s2": 1}, 2)
        second = await h.create("auto", stage_run_id="sr-2", **_prior(first))
        await h.wait_phase(second, "published")
        after = h.manager.runs[second].store.record
    # The one allowed pass was already used: the second loop is refused.
    assert after.loops == {"s3->s2": 1}
    assert calls["s2"] == 2


async def test_a_rerun_after_a_code_change_reruns_every_step_and_says_why(tmp_path):
    # A fix to a finished step must run: reusing its old output would hide the fix.
    calls: Counter = Counter()
    async with EngineHarness(_spec(calls, fail_s3=[True, False]), tmp_path / "runs") as h:
        first = await h.create("auto", stage_run_id="sr-1")
        await h.wait_phase(first, "failed")
        h.manager.build = "code-after-the-fix"
        second = await h.create("auto", stage_run_id="sr-2", **_prior(first))
        await h.wait_phase(second, "published")
        await h.wait_delivered(second)
        events = await h.events(second)
        assert calls == {"s1": 2, "s2": 2, "s3": 2, "s4": 1}
        assert [e for e in events if e["type"] == "boom.run_reused"] == []
        skipped = [e for e in events if e["type"] == "boom.run_not_reused"]
        assert len(skipped) == 1 and skipped[0]["payload"]["reason"] == "code_changed"


async def test_nothing_adopted_means_no_loop_or_attempt_count_is_carried(tmp_path):
    calls: Counter = Counter()
    spec = _spec(calls, fail_s3=[False, True, False], loop_s3=[True, False, True])
    async with EngineHarness(spec, tmp_path / "runs") as h:
        first = await h.create("auto", stage_run_id="sr-1")
        await h.wait_phase(first, "failed")
        before = h.manager.runs[first].store.record
        assert (before.loops, before.attempt) == ({"s3->s2": 1}, 2)
        shutil.rmtree(h.manager.runs[first].store.path / "steps")  # no step can be adopted
        second = await h.create("auto", stage_run_id="sr-2", **_prior(first))
        await h.wait_phase(second, "published")
        after = h.manager.runs[second].store.record
        events = await h.events(second)
    assert (after.loops, after.attempt) == ({}, 1)
    assert [e for e in events if e["type"] == "boom.run_reused"] == []


async def _rerun_after_failure(tmp_path, **changed):
    calls: Counter = Counter()
    async with EngineHarness(_spec(calls, fail_s3=[True, False]), tmp_path / "runs") as h:
        first = await h.create("auto", stage_run_id="sr-1")
        await h.wait_phase(first, "failed")
        second = await h.create("auto", stage_run_id="sr-2", **_prior(first), **changed)
        await h.wait_phase(second, "published")
        await h.wait_delivered(second)
    return calls


async def test_other_models_start_every_step_again(tmp_path):
    models = keys()["models"]
    models["stage"]["model"] = "another-model"
    calls = await _rerun_after_failure(tmp_path, models=models)
    assert calls == {"s1": 2, "s2": 2, "s3": 2, "s4": 1}


async def test_another_key_for_the_same_models_still_reuses(tmp_path):
    models = keys()["models"]
    for role in models.values():
        role["api_key"] = "a-new-key-123456"
    calls = await _rerun_after_failure(tmp_path, models=models)
    assert calls == {"s1": 1, "s2": 1, "s3": 2, "s4": 1}


async def test_another_profile_starts_every_step_again(tmp_path):
    calls = await _rerun_after_failure(tmp_path, profile={"domain": "ml"})
    assert calls == {"s1": 2, "s2": 2, "s3": 2, "s4": 1}


async def test_another_review_policy_starts_every_step_again(tmp_path):
    calls = await _rerun_after_failure(tmp_path, review_policy={"max_auto_revisions": 1})
    assert calls == {"s1": 2, "s2": 2, "s3": 2, "s4": 1}


async def test_a_prior_run_without_a_build_is_unknown_code_not_changed_code(tmp_path):
    calls: Counter = Counter()
    async with EngineHarness(_spec(calls, fail_s3=[True, False]), tmp_path / "runs") as h:
        first = await h.create("auto", stage_run_id="sr-1")
        await h.wait_phase(first, "failed")
        h.manager.runs[first].store.update(build=None)
        second = await h.create("auto", stage_run_id="sr-2", **_prior(first))
        await h.wait_phase(second, "published")
        await h.wait_delivered(second)
        events = await h.events(second)
    assert calls == {"s1": 2, "s2": 2, "s3": 2, "s4": 1}
    skipped = [e for e in events if e["type"] == "boom.run_not_reused"]
    assert len(skipped) == 1 and skipped[0]["payload"]["reason"] == "unknown_code"


def test_the_code_fingerprint_covers_the_contract(monkeypatch):
    from logos_engine.runtime import manager  # noqa: PLC0415

    real = manager.importlib.import_module

    def without_contract(name):
        if name == "logos_contract":
            raise ImportError(name)
        return real(name)

    before = manager.code_fingerprint("boom")
    monkeypatch.setattr(manager.importlib, "import_module", without_contract)
    assert manager.code_fingerprint("boom") != before
