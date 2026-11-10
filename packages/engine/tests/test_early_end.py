"""A run its settings end early: it publishes after the step they name, with the output they
name as its primary artifact; without such settings every step runs."""

from dataclasses import replace

from logos_engine.testing import EngineHarness, FakeLLMFactory, SampleHooks, sample_spec
from logos_engine.testing.sample import NOTES


def _spec(hooks: SampleHooks):
    return replace(
        sample_spec(hooks),
        early_end=lambda ctx: ("collect", NOTES) if ctx.settings.tone == "brief" else None,
    )


async def _harness(tmp_path, hooks, **settings) -> EngineHarness:
    harness = EngineHarness(
        _spec(hooks),
        tmp_path / "runs",
        client_factory=FakeLLMFactory({"review": ["PASS"]}),
        settings=settings,
    )
    return await harness.start()


async def test_settings_that_end_the_run_early_publish_the_named_output(tmp_path):
    hooks = SampleHooks()
    h = await _harness(tmp_path, hooks, tone="brief")
    try:
        run_id = await h.create("auto")
        await h.wait_phase(run_id, "published")
        assert hooks.calls["collect"] == 1 and hooks.calls["write"] == 0
        primary = [meta for meta, _ in h.platform.artifacts.values() if meta.primary]
        assert [m.schema_id for m in primary] == ["sample.notes/v1"]
    finally:
        await h.stop()


async def test_without_them_every_step_runs(tmp_path):
    hooks = SampleHooks()
    h = await _harness(tmp_path, hooks, tone="plain")
    try:
        run_id = await h.create("auto")
        await h.wait_phase(run_id, "published")
        assert hooks.calls["write"] == 1 and hooks.calls["review"] == 1
        primary = [meta for meta, _ in h.platform.artifacts.values() if meta.primary]
        assert [m.schema_id for m in primary] == ["sample.report/v1"]
    finally:
        await h.stop()
