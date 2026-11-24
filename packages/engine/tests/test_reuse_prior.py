"""A rerun starts from the finished steps of the prior run (``inputs.prior_engine_run_id``)."""

from collections import Counter

from logos_contract import Phase

from logos_engine import EngineSpec, Step, StepResult
from logos_engine.testing import EngineHarness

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


async def test_unknown_prior_run_starts_fresh(tmp_path):
    calls: Counter = Counter()
    async with EngineHarness(_spec(calls, fail_s3=[]), tmp_path / "runs") as h:
        for prior in ("run-doesnotexist", "../escape"):
            run_id = await h.create("auto", stage_run_id=f"sr-{prior[-3:]}", **_prior(prior))
            await h.wait_phase(run_id, "published")
    assert calls["s1"] == 2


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
