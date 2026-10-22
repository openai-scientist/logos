"""The run's key is the only key; the environment is never read."""

import pytest

from logos_hypothesis.llm.factory import build_llm
from logos_hypothesis.llm.models import LLMConfigError


def test_build_llm_uses_explicit_key_without_env(monkeypatch):
    monkeypatch.delenv("HYPOTHESIS_LLM_API_KEY", raising=False)
    client = build_llm(model="stage", base_url="http://model.test", api_key="sk-x")
    assert client._client._http.headers["authorization"] == "Bearer sk-x"
    client.close()


def test_empty_key_does_not_fall_back_to_env(monkeypatch):
    monkeypatch.setenv("HYPOTHESIS_LLM_API_KEY", "fixture-env-key")
    with pytest.raises(LLMConfigError):
        build_llm(model="stage", base_url="http://model.test", api_key="")
