"""A back edge reruns the step sent back to and the step that sent back; a step between them
reruns only when a file it read changed."""

from collections import Counter

from logos_contract import Phase

from logos_engine import EngineSpec, Step, StepResult
from logos_engine.testing import EngineHarness

KEYS = ["s1", "s2", "s3", "s4", "s5"]


def _spec(calls: Counter, *, s2_changes: bool, stale_only: bool = True) -> EngineSpec:
    """``s3`` reads ``s1`` only; ``s4`` reads ``s2``; ``s4`` sends back to ``s2`` once."""
    loops = [True]

    def run(key: str):
        def go(ctx):
            calls[key] += 1
            if key == "s3":
                ctx.read_text("s1", "s1.txt")
            if key == "s4":
                ctx.read_text("s2", "s2.txt")
                if loops and loops.pop(0):
                    return StepResult(outputs={"s4.txt": "x"}, next="s2")
            text = f"{key} {calls[key]}" if key == "s2" and s2_changes else f"{key} output"
            extra = {"out.md": "done"} if key == "s5" else {}
            return StepResult(outputs={f"{key}.txt": text, **extra})

        return go

    return EngineSpec(
        engine_key="loop",
        version="1",
        steps=[Step(k, k, Phase.drafting, run(k)) for k in KEYS],
        primary_artifact="out.md",
        output_schemas={"out.md": "loop.out/v1", **{f"{k}.txt": f"loop.{k}/v1" for k in KEYS}},
        edges={"s4": ["s2"]},
        max_loops={("s4", "s2"): 1},
        rerun_stale_only=stale_only,
    )


async def _calls(tmp_path, **kw) -> Counter:
    calls: Counter = Counter()
    async with EngineHarness(_spec(calls, **kw), tmp_path / "runs") as h:
        run = await h.create("auto")
        await h.wait_phase(run, "published")
    return calls


async def test_a_step_between_that_read_nothing_changed_keeps_its_output(tmp_path):
    calls = await _calls(tmp_path, s2_changes=True)
    assert calls == {"s1": 1, "s2": 2, "s3": 1, "s4": 2, "s5": 1}


async def test_the_step_that_sent_back_reruns_even_when_nothing_it_read_changed(tmp_path):
    calls = await _calls(tmp_path, s2_changes=False)
    assert calls["s4"] == 2 and calls["s3"] == 1


async def test_without_the_option_every_step_between_reruns(tmp_path):
    calls = await _calls(tmp_path, s2_changes=True, stale_only=False)
    assert calls == {"s1": 1, "s2": 2, "s3": 2, "s4": 2, "s5": 1}
