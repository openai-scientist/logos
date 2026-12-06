"""An engine that delivers each step: the declared outputs of a step go up as soon as the step is
done, once per content of each name; the primary goes up at the end, as the primary."""

import asyncio
from dataclasses import replace

from logos_contract import Phase

from logos_engine import EngineSpec, Step, StepResult
from logos_engine.testing import EngineHarness, FakeLLMFactory, SampleHooks, sample_spec
from logos_engine.testing.harness import keys
from logos_engine.testing.sample import NOTES, REPORT

PAPER = "paper.md"
DRAFT = "outline-draft.json"


async def test_a_resumed_run_does_not_upload_again_what_went_up(tmp_path):
    hooks = SampleHooks(block=asyncio.Event())  # `write` never finishes in the first process
    spec = replace(sample_spec(hooks), deliver_each_step=True)
    h = EngineHarness(spec, tmp_path / "runs", client_factory=FakeLLMFactory({"review": ["PASS"]}))
    await h.start()
    try:
        run_id = await h.create("auto")
        await h.platform.wait_for(lambda: hooks.calls["write"] == 1)
        assert [meta.filename for meta, _ in h.platform.artifacts.values()] == [NOTES]
        h.spec = replace(sample_spec(SampleHooks()), deliver_each_step=True)
        await h.restart()
        assert (await h.resume(run_id, keys())).status_code == 200
        await h.wait_phase(run_id, "published")
        uploaded = [(meta.filename, meta.primary) for meta, _ in h.platform.artifacts.values()]
        assert uploaded == [(NOTES, False), (REPORT, True)]
    finally:
        await h.stop()


def _drafting(draft) -> EngineSpec:
    return EngineSpec(
        engine_key="demo",
        version="1",
        steps=[Step("draft", "Draft", Phase.drafting, draft)],
        primary_artifact=PAPER,
        output_schemas={PAPER: "demo.paper/v1", DRAFT: "demo.outline_draft/v1"},
        deliver_each_step=True,
    )


async def test_the_primary_is_never_delivered_before_the_run_publishes(tmp_path):
    def draft(ctx):
        ctx.write(PAPER, "paper")
        ctx.deliver_blocking(PAPER)
        return StepResult()

    async with EngineHarness(_drafting(draft), tmp_path / "runs") as h:
        run_id = await h.create("auto")
        state = await h.wait_phase(run_id, "failed")
        assert state["failure"]["code"] == "DELIVER_PRIMARY"
        assert not h.platform.artifacts
