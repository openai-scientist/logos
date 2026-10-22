import httpx
import pytest
from logos_contract import ModelConfig, ModelRole
from logos_engine import StepError, UsageMeter

from logos_experiment_design.activity import activity_of
from logos_experiment_design.client import make_client_factory
from logos_experiment_design.config import ExperimentDesignSettings


def _model(**extra):
    return ModelConfig(
        provider="openai_compatible",
        base_url="http://llm.test/v1",
        model="m",
        api_key="sk-secret",
        **({"extra": extra} if extra else {}),
    )


def test_client_charges_the_usage_meter_by_role():
    usage = UsageMeter()
    client = make_client_factory()(
        ModelRole.review,
        _model(max_tokens=99),
        usage,
        ExperimentDesignSettings(retry_base_delay=0.5),
    )
    assert client.role == "review" and client.cfg.max_tokens == 99
    assert client.cfg.retry_base_delay == 0.5  # a run setting reaches the client
    body = {
        "choices": [{"message": {"content": "hi"}}],
        "usage": {"prompt_tokens": 7, "completion_tokens": 3},
    }
    client._http = httpx.Client(
        transport=httpx.MockTransport(lambda r: httpx.Response(200, json=body))
    )
    client.complete([{"role": "user", "content": "x"}], [], tool_choice=None)
    assert usage.snapshot() == {
        "review": {"input_tokens": 7, "output_tokens": 3, "cached_tokens": 0}
    }


def test_client_needs_a_key_and_a_base_url():
    factory = make_client_factory()
    no_key = ModelConfig(provider="openai_compatible", base_url="http://x", model="m")
    with pytest.raises(StepError, match="api_key"):
        factory(ModelRole.stage, no_key, UsageMeter(), ExperimentDesignSettings())
    no_url = ModelConfig(provider="openai_compatible", model="m", api_key="k")
    with pytest.raises(StepError, match="unsupported model provider"):
        factory(ModelRole.stage, no_url, UsageMeter(), ExperimentDesignSettings())


def test_journal_events_become_activity_under_a_persona():
    started = activity_of("agent.started", {"role": "framing", "stage": 2})
    assert started["type"] == "experiment_design.agent.started" and started["actor"] == "strategist"
    routed = activity_of("route", {"choice": "CHECK", "automatic": True})
    assert routed["payload"] == {"choice": "CHECK", "automatic": True}
    assert activity_of("provider.response", {}) is None
    assert activity_of("calculation", {"result": {"status": "not_computed"}}) is None


def test_client_factory_builds_the_shared_client():
    from logos_engine import OpenAIClient

    client = make_client_factory()(
        ModelRole.stage, _model(), UsageMeter(), ExperimentDesignSettings()
    )
    assert isinstance(client, OpenAIClient)
    assert client.cfg.base_url == "http://llm.test/v1" and client.role == "stage"
