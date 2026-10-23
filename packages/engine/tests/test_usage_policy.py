"""The one usage policy of every engine: ``OpenAIClient`` charges the run's meter."""

import httpx
import pytest

from logos_engine import UsageMeter, settle_attempts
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


@pytest.mark.parametrize("code", [408, 504, 524])
def test_unknown_usage_codes_are_charged_like_a_timeout(code):
    client, usage, assumed = metered(
        [httpx.Response(code), httpx.Response(200, json=body(prompt=10, completion=1))]
    )
    client.complete(MESSAGES, [], tool_choice=None)
    assert usage.total == 11 + 110 and assumed == [("review", 110, "ceiling")]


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


def test_the_request_max_tokens_bounds_a_call_that_overrides_it():
    client, usage, _ = metered([httpx.Response(200, json=body(usage=False))])
    client.complete(MESSAGES, [], tool_choice=None, max_tokens=30)
    assert usage.total == 30


def test_cached_tokens_count_as_input_and_are_kept_for_reports():
    client, usage, assumed = metered(
        [httpx.Response(200, json=body(prompt=10, completion=2, cached=6))]
    )
    client.complete(MESSAGES, [], tool_choice=None)
    assert usage.snapshot() == {
        "review": {"input_tokens": 10, "output_tokens": 2, "cached_tokens": 6}
    }
    assert usage.budget.used == 12 and assumed == []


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


def test_settle_attempts_marks_tokens_and_bounds():
    attempts = [
        {"status": "error", "tokens_in": None, "tokens_out": None},
        {"status": "error", "tokens_in": 0, "tokens_out": 0},
        {"status": "success", "tokens_in": 20, "tokens_out": 5, "tokens_cached": 8},
    ]
    settle_attempts(attempts, 50)
    assert [(a["tokens"], a["usage_bound"]) for a in attempts] == [
        (70, "ceiling"),
        (0, None),
        (25, None),
    ]


async def test_the_run_context_publishes_usage_assumed_as_an_activity(tmp_path):
    from logos_contract import Phase

    from logos_engine import EngineSpec, Step, StepResult
    from logos_engine.testing import EngineHarness

    answers = [httpx.ReadTimeout("slow"), httpx.Response(200, json=body(prompt=40, completion=5))]

    def factory(role, config, usage, settings=None):
        def handler(request):
            answer = answers.pop(0)
            if isinstance(answer, Exception):
                raise answer
            return answer

        cfg = LLMConfig(base_url="http://m/v1", model="m", retry_base_delay=0.0, max_tokens=100)
        return OpenAIClient(
            cfg, "k", role=role.value, transport=httpx.MockTransport(handler), usage=usage
        )

    def s0(ctx):
        ctx.llm("stage").complete(MESSAGES, [], tool_choice=None)
        return StepResult(outputs={"out.md": "ok"})

    spec = EngineSpec(
        engine_key="pp",
        version="1",
        steps=[Step("s0", "S0", Phase.drafting, s0)],
        primary_artifact="out.md",
        output_schemas={"out.md": "pp.out/v1"},
        activity_types=["pp.usage.assumed"],
    )
    async with EngineHarness(spec, tmp_path / "runs", client_factory=factory) as h:
        run_id = await h.create("auto")
        await h.wait_phase(run_id, "published")
        (event,) = h.platform.of_type("pp.usage.assumed")
        assert event.payload == {"role": "stage", "tokens": 140, "bound": "ceiling"}
