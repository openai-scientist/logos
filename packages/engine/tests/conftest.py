import pytest

from logos_engine.testing import EngineHarness, FakeLLMFactory, SampleHooks, sample_spec


@pytest.fixture
async def make(tmp_path):
    """Build a started harness around the sample engine; all are stopped after the test."""
    started: list[EngineHarness] = []

    async def build(*, hooks=None, replies=None, **kwargs) -> EngineHarness:
        factory = FakeLLMFactory(replies or {"review": ["PASS"]})
        harness = EngineHarness(
            sample_spec(hooks or SampleHooks()), tmp_path / "runs", client_factory=factory, **kwargs
        )
        started.append(harness)
        return await harness.start()

    yield build
    for harness in started:
        await harness.stop()
