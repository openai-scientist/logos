"""decide() through the real client factory: the hypothesis client is a tool-calling client."""

import json

import httpx
from logos_contract import ModelConfig, ModelRole
from logos_engine import Question, TokenBudget, UsageMeter, decide

from logos_hypothesis.engine import build_spec
from logos_hypothesis.kit import Kit
from logos_hypothesis.llm.factory import client_factory
from logos_hypothesis.settings import HypothesisSettings


class Ctx:
    """Just what decide touches; the client comes from the real factory."""

    engine_key = "hypothesis"
    integrations: dict = {}

    def __init__(self, handler, monkeypatch):
        transport = httpx.MockTransport(handler)
        real_client = httpx.Client  # the patch below replaces httpx.Client itself
        monkeypatch.setattr(
            "logos_engine.llm.httpx.Client",
            lambda **kwargs: real_client(**{**kwargs, "transport": transport}),
        )
        monkeypatch.setattr("logos_engine.llm.time.sleep", lambda _s: None)  # the engine backoff
        self.budget = TokenBudget(1_000_000, name="stage")
        self.usage = UsageMeter(budget=self.budget)
        self.settings = HypothesisSettings()
        self._client = None

    def llm_tools(self, role):
        if self._client is None:
            config = ModelConfig(
                provider="openai_compatible", model="m", base_url="http://m.test", api_key="k"
            )
            self._client = client_factory()(ModelRole(role), config, self.usage, self.settings)
        return self._client

    def emit(self, *args, **kwargs):
        pass

    def checkpoint(self):
        pass


QUESTIONS = {"q": Question("Pick", {"A": "first", "B": "second"}, safe="A")}


def _answer(choice):
    return {
        "choices": [
            {
                "message": {
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "c1",
                            "type": "function",
                            "function": {
                                "name": "answer",
                                "arguments": json.dumps(
                                    {"q": {"choice": choice, "confidence": 0.8}}
                                ),
                            },
                        }
                    ],
                },
                "finish_reason": "tool_calls",
            }
        ],
        "usage": {"prompt_tokens": 11, "completion_tokens": 4},
    }


async def test_decide_uses_the_llm_and_charges_usage_once(monkeypatch):
    seen: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        return httpx.Response(200, json=_answer("B"))

    ctx = Ctx(handler, monkeypatch)
    result = await decide(ctx, "d", {}, QUESTIONS)
    assert result["q"].choice == "B" and result["q"].source == "llm"
    assert len(seen) == 1 and seen[0]["stream"] is False
    assert seen[0]["tool_choice"] == "auto" and seen[0]["tools"]
    assert ctx.usage.snapshot()["review"] == {
        "input_tokens": 11,
        "output_tokens": 4,
        "cached_tokens": 0,
    }


async def test_a_transient_error_is_retried(monkeypatch):
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        if len(calls) == 1:
            return httpx.Response(503)
        return httpx.Response(200, json=_answer("B"))

    ctx = Ctx(handler, monkeypatch)
    result = await decide(ctx, "d", {}, QUESTIONS)
    assert len(calls) == 2 and result["q"].source == "llm"


def test_the_engine_declares_typesafe() -> None:
    assert "typesafe" in build_spec(Kit()).optional_integrations


def test_the_typesafe_sdk_is_installed_with_the_engine():
    # Live run 7: the engine declared typesafe but its image lacked the SDK, so decide never
    # reached TypeSafe ("No module named 'typesafe_sdk'").
    import importlib.util

    assert importlib.util.find_spec("typesafe_sdk") is not None
