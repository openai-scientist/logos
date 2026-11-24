"""The one usage policy of every engine: ``OpenAIClient`` charges the run's meter."""

import httpx
import pytest

from logos_engine import UsageMeter
from logos_engine.budget import TokenBudget
from logos_engine.llm import LLMConfig, OpenAIClient
from logos_engine.provider import ProviderRejected, ProviderUnavailable

MESSAGES = [{"role": "user", "content": "hi"}]


def body(prompt=7, completion=3, cached=None, usage=True):
    out = {"choices": [{"message": {"content": "ok"}}]}
    if usage:
        out["usage"] = {"prompt_tokens": prompt, "completion_tokens": completion}
        if cached is not None:
            out["usage"]["prompt_tokens_details"] = {"cached_tokens": cached}
    return out


def metered(answers, *, max_tokens=100, role="review", **cfg_kw):
    """A client over scripted answers (a Response, or an exception to raise) and its meter."""
    assumed = []
    usage = UsageMeter(budget=TokenBudget(10_000, name="stage"))
    usage.on_assumed = lambda *args: assumed.append(args)
    queue = list(answers)

    def handler(request):
        answer = queue.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    cfg = LLMConfig(
        base_url="http://m/v1", model="m", retry_base_delay=0.0, max_tokens=max_tokens, **cfg_kw
    )
    client = OpenAIClient(cfg, "k", role=role, transport=httpx.MockTransport(handler), usage=usage)
    return client, usage, assumed


def test_a_timeout_then_a_success_charges_the_retry_input_plus_max_tokens():
    client, usage, assumed = metered(
        [httpx.ReadTimeout("slow"), httpx.Response(200, json=body(prompt=40, completion=5))]
    )
    client.complete(MESSAGES, [], tool_choice=None)
    # the success: 40 + 5; the timed-out attempt: its identical retry's 40 input + max_tokens 100
    assert usage.total == 45 + 140
    assert usage.snapshot().keys() == {"review"}
    assert assumed == [("review", 140, "ceiling")]


def test_an_outage_without_a_success_charges_max_tokens_per_attempt():
    client, usage, assumed = metered([httpx.ConnectError("down")] * 3, max_retries=2)
    with pytest.raises(ProviderUnavailable):
        client.complete(MESSAGES, [], tool_choice=None)
    assert usage.total == 300 and [a[2] for a in assumed] == ["max_tokens"] * 3


def test_503_did_no_work_and_counts_zero():
    client, usage, assumed = metered(
        [httpx.Response(503), httpx.Response(200, json=body(prompt=7, completion=3))]
    )
    client.complete(MESSAGES, [], tool_choice=None)
    assert usage.total == 10 and assumed == []


def test_a_4xx_rejection_counts_zero():
    client, usage, assumed = metered([httpx.Response(401, json={"error": "bad key"})])
    with pytest.raises(ProviderRejected):
        client.complete(MESSAGES, [], tool_choice=None)
    assert usage.total == 0 and assumed == []


def test_a_2xx_without_usage_is_charged_max_tokens():
    client, usage, assumed = metered([httpx.Response(200, json=body(usage=False))])
    client.complete(MESSAGES, [], tool_choice=None)
    assert usage.total == 100 and assumed == [("review", 100, "max_tokens")]


def test_an_unmetered_call_charges_nothing_and_hands_every_attempt_to_the_caller():
    client, usage, assumed = metered(
        [httpx.ReadTimeout("slow"), httpx.Response(200, json=body(prompt=9, completion=1))]
    )
    reply = client.complete(MESSAGES, [], tool_choice=None, metered=False)
    assert usage.total == 0 and assumed == []
    # the timed-out attempt is bound by its retry's input plus max_tokens; the caller charges both
    assert [(a["tokens"], a["usage_bound"]) for a in reply.attempts] == [
        (109, "ceiling"),
        (10, None),
    ]

    client, usage, assumed = metered([httpx.ConnectError("down")] * 2, max_retries=1)
    with pytest.raises(ProviderUnavailable) as caught:
        client.complete(MESSAGES, [], tool_choice=None, metered=False)
    assert usage.total == 0 and assumed == []
    assert [(a["tokens"], a["usage_bound"]) for a in caught.value.attempts] == [
        (100, "max_tokens"),
        (100, "max_tokens"),
    ]
