"""All three engines build the one engine client: the same outage gives the same retries and the
same charged usage (brief t2: one model-call policy)."""

import httpx
import pytest
from logos_contract import ModelConfig, ModelRole
from logos_dataset.client import make_client_factory as dataset_factory
from logos_dataset.settings import DatasetSettings
from logos_engine import LLMConfig, OpenAIClient, ProviderUnavailable, UsageMeter
from logos_hypothesis.llm.factory import client_factory as hypothesis_factory
from logos_hypothesis.settings import HypothesisSettings

from logos_experiment_design.client import make_client_factory as design_factory
from logos_experiment_design.settings import ExperimentDesignSettings

MESSAGES = [{"role": "user", "content": "hi"}]
OK = {
    "choices": [{"message": {"content": "ok"}}],
    "usage": {"prompt_tokens": 40, "completion_tokens": 5},
}
ENGINES = {
    "hypothesis": (hypothesis_factory, HypothesisSettings),
    "experiment_design": (design_factory, ExperimentDesignSettings),
    "dataset": (dataset_factory, DatasetSettings),
}


def engine_client(name, usage, transport, **extra):
    factory, settings = ENGINES[name]
    model = ModelConfig(
        provider="openai_compatible",
        base_url="http://llm.test/v1",
        model="m",
        api_key="k",
        **({"extra": extra} if extra else {}),
    )
    client = factory()(ModelRole.stage, model, usage, settings())
    client = getattr(client, "_client", client)  # hypothesis wraps the engine client
    assert isinstance(client, OpenAIClient)
    client._http = httpx.Client(transport=httpx.MockTransport(transport))
    return client


def run(name, answers, monkeypatch, **extra):
    """(calls made, charged tokens, whether the call raised ProviderUnavailable)."""
    monkeypatch.setattr("logos_engine.llm.time.sleep", lambda _s: None)
    # the waits are skipped, so a clock that runs on a busy machine must not spend the deadline
    monkeypatch.setattr("logos_engine.llm.time.monotonic", lambda: 0.0)
    # the backoff has a random 0.8-1.2 jitter, and four jittered waits can pass the retry budget
    monkeypatch.setattr("logos_engine.llm.random.uniform", lambda low, high: (low + high) / 2)
    queue, calls = list(answers), []

    def handler(request):
        calls.append(1)
        answer = queue.pop(0) if len(queue) > 1 else queue[0]
        if isinstance(answer, Exception):
            raise answer
        return answer

    usage = UsageMeter()
    client = engine_client(name, usage, handler, **extra)
    try:
        client.complete(MESSAGES, [], tool_choice=None)
        unavailable = False
    except ProviderUnavailable:
        unavailable = True
    return len(calls), usage.total, unavailable


SCENARIOS = {
    "timeout_then_success": [httpx.ReadTimeout("slow"), httpx.Response(200, json=OK)],
    "persistent_timeout": [httpx.ReadTimeout("slow")],
    "persistent_503": [httpx.Response(503)],
}
MAX_TOKENS = LLMConfig.model_fields["max_tokens"].default
ATTEMPTS = LLMConfig.model_fields["max_retries"].default + 1


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("scenario", SCENARIOS)
def test_the_same_outage_gives_the_same_retries_and_charge(engine, scenario, monkeypatch):
    expected = {
        "timeout_then_success": (2, 45 + 40 + MAX_TOKENS, False),
        "persistent_timeout": (ATTEMPTS, ATTEMPTS * MAX_TOKENS, True),
        "persistent_503": (ATTEMPTS, 0, True),
    }[scenario]
    assert run(engine, SCENARIOS[scenario], monkeypatch) == expected


@pytest.mark.parametrize("engine", ENGINES)
def test_model_config_extra_sets_retries_for_every_engine(engine, monkeypatch):
    calls, _, unavailable = run(
        engine, [httpx.Response(503)], monkeypatch, max_retries=1, timeout_sec=5
    )
    assert (calls, unavailable) == (2, True)
