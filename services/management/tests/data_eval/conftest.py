import pytest

from management.configuration.agent_models import seed_profiles


@pytest.fixture
async def model_env(harness, monkeypatch):
    """A scripted model: the environment of a first start fills the Platform's profiles."""
    monkeypatch.setenv("LOGOS_AGENT_BASE_URL", "http://model.invalid/v1")
    monkeypatch.setenv("LOGOS_AGENT_API_KEY", "test-only")
    monkeypatch.setenv("LOGOS_AGENT_MODEL", "scripted")
    await seed_profiles(harness.factory, harness.app.state.secret_box)
