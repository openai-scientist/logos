"""The client factory builds the shared client from the run request."""

import httpx
import pytest
from logos_contract import ModelConfig, ModelRole
from logos_engine import OpenAIClient, StepError, UsageMeter

from logos_dataset.client import make_client_factory
from logos_dataset.settings import DatasetSettings


def model(**fields) -> ModelConfig:
    return ModelConfig(
        provider="openai_compatible",
        base_url="http://gw.test/v1",
        model="gpt-test",
        api_key="sk-secret",
        **fields,
    )


def test_client_factory_builds_the_shared_client():
    usage = UsageMeter()
    client = make_client_factory()(
        ModelRole.stage,
        model(extra={"max_tokens": 777}),
        usage,
        DatasetSettings(retry_base_delay=0),
    )
    assert isinstance(client, OpenAIClient)
    assert (client.cfg.model, client.cfg.max_tokens, client.cfg.retry_base_delay) == (
        "gpt-test",
        777,
        0,
    )
    assert client.role == "stage"


def test_a_missing_key_is_a_validation_error():
    config = ModelConfig(provider="openai_compatible", base_url="http://gw.test", model="m")
    with pytest.raises(StepError) as error:
        make_client_factory()(ModelRole.stage, config, UsageMeter(), DatasetSettings())
    assert error.value.code == "VALIDATION_ERROR"


def test_usage_goes_to_the_run_meter():
    usage = UsageMeter()
    client = make_client_factory()(ModelRole.stage, model(), usage, DatasetSettings())
    body = {
        "choices": [{"message": {"content": "hi", "tool_calls": []}}],
        "usage": {"prompt_tokens": 7, "completion_tokens": 3},
    }
    client._http = httpx.Client(
        transport=httpx.MockTransport(lambda r: httpx.Response(200, json=body))
    )
    client.complete([{"role": "user", "content": "x"}], [], tool_choice=None)
    assert usage.snapshot()["stage"] == {
        "input_tokens": 7,
        "output_tokens": 3,
        "cached_tokens": 0,
    }
