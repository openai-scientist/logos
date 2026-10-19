import pytest

from logos_experiment_design.agents.resources import http


@pytest.fixture(autouse=True)
def _no_retry_delay(monkeypatch):
    monkeypatch.setattr(http, "RETRY_DELAY", 0)
