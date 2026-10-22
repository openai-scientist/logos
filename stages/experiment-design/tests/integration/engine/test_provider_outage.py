"""A provider outage during design pauses the run instead of failing it."""

import pytest
from logos_engine import ProviderUnavailable, runner

from tests.integration.engine.conftest import Factory, RoleProvider, create

pytestmark = pytest.mark.slow


class DesignOutage(RoleProvider):
    """Raises the shared client's outage error for the design agent."""

    def complete(self, messages, tools, **kwargs):
        if "Role: design." in messages[1]["content"]:
            raise ProviderUnavailable("model request failed: HTTP 503")
        return super().complete(messages, tools, **kwargs)


class OutageFactory(Factory):
    def __call__(self, role, config, usage, settings=None):
        return DesignOutage(role, usage, self.tweak)


async def test_a_503_outage_during_design_pauses_the_run(make, monkeypatch):
    monkeypatch.setattr(runner, "PROVIDER_WAITS", tuple(0 for _ in runner.PROVIDER_WAITS))
    h = await make(factory=OutageFactory(lambda role, body: body))
    run_id = await create(h)
    state = await h.wait_phase(run_id, "paused", timeout=60)
    assert state["pause_reason"] == "interrupted"
