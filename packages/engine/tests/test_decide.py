"""decide: TypeSafe, then one LLM call, then the safe option; only an outage raises."""

import hashlib
import importlib
import json
import sys
from dataclasses import dataclass, replace
from types import ModuleType, SimpleNamespace

import pytest
from logos_contract import ModelConfig, ModelRole
from pydantic import SecretStr

from logos_engine import Question, SpecError, UsageMeter, decide
from logos_engine.budget import TokenBudget
from logos_engine.testing import FakeLLMFactory, tool_reply

# the package attribute `decide` is the function, so the module is imported by name
decide_module = importlib.import_module("logos_engine.decide")

OPTIONS = {"REVISE": "edit the plan", "REFRAME": "redo the framing"}
QUESTIONS = {"next": Question("Pick the route", OPTIONS, safe="REVISE")}
STATE = {"findings": ["F1"]}


class StubCtx:
    """Just what decide touches."""

    engine_key = "demo"

    def __init__(self, *, typesafe=True, tool_replies=()):
        self.integrations = {"typesafe": SecretStr("k")} if typesafe else {}
        self.budget = TokenBudget(10**9, name="stage")
        self.usage = UsageMeter(budget=self.budget)
        self.events: list[tuple[str, dict]] = []
        self.factory = FakeLLMFactory(tool_replies={"review": list(tool_replies)})
        self.client = None

    def llm_tools(self, role):
        if self.client is None:
            config = ModelConfig(provider="openai_compatible", model="m")
            self.client = self.factory(ModelRole(role), config, self.usage)
        return self.client

    def emit(self, activity_type, payload, summary=None):
        self.events.append((activity_type, payload))

    def checkpoint(self):
        pass


class FakeTypeSafe:
    def __init__(self, choices=("REVISE",), usage=(12, 3)):
        self.choices = list(choices)  # one per call; an Exception instance is raised
        self.usage = usage
        self.calls = []

    def system_one(self, **kwargs):
        self.calls.append(kwargs)
        choice = self.choices[min(len(self.calls), len(self.choices)) - 1]
        if isinstance(choice, Exception):
            raise choice
        usage = (
            SimpleNamespace(input_tokens=self.usage[0], output_tokens=self.usage[1])
            if self.usage
            else None
        )
        return SimpleNamespace(
            choices={
                "next": SimpleNamespace(
                    choice=choice, probabilities={"REVISE": 0.7, "REFRAME": 0.3}, confidence=0.7
                )
            },
            usage=usage,
        )


@dataclass
class FakeChoice:
    instructions: str
    criteria: dict


@pytest.fixture
def typesafe(monkeypatch):
    def install(client):
        # the SDK is an optional extra: the tests need only its Choice type
        sdk = ModuleType("typesafe_sdk")
        sdk.Choice = FakeChoice
        monkeypatch.setitem(sys.modules, "typesafe_sdk", sdk)
        monkeypatch.setattr(decide_module, "_typesafe_client", lambda key: client)
        return client

    return install


def answer(choice, confidence=0.9):
    return tool_reply(("answer", {"next": {"choice": choice, "confidence": confidence}}))


async def test_typesafe_choice_usage_and_activity(typesafe):
    client = typesafe(FakeTypeSafe(("REFRAME",)))
    ctx = StubCtx()
    out = (await decide(ctx, "route", STATE, QUESTIONS, model="m1"))["next"]
    assert (out.choice, out.source, out.attempts) == ("REFRAME", "typesafe", 1)
    assert out.probabilities == {"REVISE": 0.7, "REFRAME": 0.3} and out.confidence == 0.7
    assert client.calls[0]["model"] == "m1" and client.calls[0]["state"] == STATE
    assert client.calls[0]["questions"]["next"].criteria == OPTIONS
    assert ctx.usage.snapshot() == {
        "review": {"input_tokens": 12, "output_tokens": 3, "cached_tokens": 0}
    }
    (kind, payload) = ctx.events[-1]
    assert kind == "demo.decision"
    assert payload["name"] == "route" and payload["questions"] == ["next"]
    assert payload["choice"] == {"next": "REFRAME"} and payload["source"] == "typesafe"
    assert (
        payload["state_sha256"]
        == hashlib.sha256(json.dumps(STATE, sort_keys=True).encode()).hexdigest()
    )
    assert len(payload["options_sha256"]) == 64 and "findings" not in json.dumps(payload)


async def test_illegal_choice_and_errors_are_retried(typesafe):
    client = typesafe(FakeTypeSafe(("NOPE", RuntimeError("down"), "REVISE")))
    ctx = StubCtx()
    out = (await decide(ctx, "route", STATE, QUESTIONS))["next"]
    assert (out.choice, out.source, out.attempts) == ("REVISE", "typesafe", 3)
    assert len(client.calls) == 3 and "model" not in client.calls[0]
    assert ctx.usage.snapshot()["review"]["input_tokens"] == 24  # two answered calls were metered


async def test_max_attempts_caps_typesafe_calls(typesafe):
    client = typesafe(FakeTypeSafe((RuntimeError("down"),)))
    out = (await decide(StubCtx(), "route", STATE, QUESTIONS, max_attempts=1))["next"]
    assert len(client.calls) == 1 and (out.source, out.choice, out.attempts) == (
        "default",
        "REVISE",
        1,
    )


async def test_unknown_typesafe_usage_is_charged_a_ceiling(typesafe):
    typesafe(FakeTypeSafe(usage=None))
    ctx = StubCtx()
    await decide(ctx, "route", STATE, QUESTIONS)
    assert ctx.usage.total == decide_module.TYPESAFE_CEILING_TOKENS
    assert "demo.decision.usage_assumed" in [e[0] for e in ctx.events]


async def test_llm_runs_without_the_integration():
    ctx = StubCtx(typesafe=False, tool_replies=[answer("REFRAME", 1.7)])
    out = (await decide(ctx, "route", STATE, QUESTIONS))["next"]
    assert (out.choice, out.source, out.probabilities) == ("REFRAME", "llm", {"REFRAME": 1.0})
    assert out.confidence == 1.0  # clipped
    assert ctx.usage.snapshot() == {
        "review": {"input_tokens": 10, "output_tokens": 5, "cached_tokens": 0}
    }
    schema = decide_module._llm_tool(QUESTIONS)["function"]["parameters"]
    assert schema["properties"]["next"]["properties"]["choice"]["enum"] == list(OPTIONS)


async def test_llm_falls_back_after_typesafe_fails_and_repairs(typesafe):
    typesafe(FakeTypeSafe((RuntimeError("down"),)))
    ctx = StubCtx(tool_replies=[answer("MAYBE"), answer("REFRAME", 0.4)])
    out = (await decide(ctx, "route", STATE, QUESTIONS))["next"]
    assert (out.choice, out.source, out.confidence, out.attempts) == ("REFRAME", "llm", 0.4, 3)
    sent = ctx.client.messages
    assert len(sent) == 2 and sent[1][-1]["role"] == "tool"
    assert "choice must be one of" in sent[1][-1]["content"]
    assert sent[1][-2]["role"] == "assistant"  # the repair sees the answer it fixes


async def test_a_metered_capable_client_is_charged_once_per_llm_call():
    from logos_engine.agent import Reply

    class Metered:
        """Like OpenAIClient: charges a call itself unless it is made with metered=False."""

        def __init__(self, usage):
            self.usage, self.sent = usage, []

        def complete(self, messages, tools, *, metered=True):
            self.sent.append(metered)
            if metered:
                self.usage.add("review", 10, 5)
            attempt = {"status": "success", "tokens": 15, "usage_bound": None}
            attempt |= {"tokens_in": 10, "tokens_out": 5, "tokens_cached": 0}
            scripted = answer("REFRAME")
            return Reply(tool_calls=scripted.tool_calls, usage=scripted.usage, attempts=(attempt,))

    ctx = StubCtx(typesafe=False)
    ctx.client = Metered(ctx.usage)
    out = (await decide(ctx, "route", STATE, QUESTIONS))["next"]
    assert out.source == "llm" and ctx.client.sent == [False]
    assert ctx.usage.snapshot() == {
        "review": {"input_tokens": 10, "output_tokens": 5, "cached_tokens": 0}
    }
    assert ctx.budget.used == 15  # not 30: the reply is charged by decide alone


async def test_a_failed_llm_call_is_charged_its_attempts():
    class Failing:
        def complete(self, messages, tools, *, metered=True):
            exc = RuntimeError("timed out")
            exc.attempts = ({"status": "timeout", "tokens": 40, "usage_bound": 40},)
            raise exc

    ctx = StubCtx(typesafe=False)
    ctx.client = Failing()
    out = (await decide(ctx, "route", STATE, QUESTIONS))["next"]
    assert out.source == "default"
    assert ctx.budget.used == 40  # the failed call, charged at its bound


async def test_both_fail_returns_safe_option(typesafe):
    typesafe(FakeTypeSafe((RuntimeError("down"),)))
    ctx = StubCtx(tool_replies=[answer("MAYBE")])
    out = (await decide(ctx, "route", STATE, QUESTIONS))["next"]
    assert (out.choice, out.source, out.confidence) == ("REVISE", "default", 0.0)
    assert len(ctx.client.messages) == 3  # one call and two repairs
    problems = ctx.events[-1][1]["problems"]
    assert ctx.events[-1][1]["source"] == "default"
    assert any(p.startswith("llm decision failed (rejected)") for p in problems)


async def test_llm_that_cannot_call_tools_falls_to_safe():
    ctx = StubCtx(typesafe=False)  # no scripted tool replies: the client raises
    out = (await decide(ctx, "route", STATE, QUESTIONS))["next"]
    assert (out.choice, out.source) == ("REVISE", "default")


def test_safe_must_be_one_of_the_options():
    with pytest.raises(SpecError, match="safe"):
        Question("Pick", OPTIONS, safe="STOP")


async def test_a_provider_outage_pauses_instead_of_taking_the_safe_option():
    from logos_engine.provider import ProviderUnavailable

    class Down:
        def complete(self, messages, tools, **kwargs):
            raise ProviderUnavailable("503 for 30 minutes")

    ctx = StubCtx(typesafe=False)
    ctx.client = Down()
    with pytest.raises(ProviderUnavailable):
        await decide(ctx, "route", STATE, QUESTIONS)


async def test_a_rerun_after_a_pause_gets_the_logged_decision_without_a_call():
    from logos_engine import MemoryLogStore

    logs = MemoryLogStore()
    first = StubCtx(typesafe=False, tool_replies=[answer("REFRAME", 0.6)])
    first.agent_logs = lambda: logs
    before = (await decide(first, "route", STATE, QUESTIONS))["next"]
    rerun = StubCtx(typesafe=False, tool_replies=[answer("REVISE")])
    rerun.agent_logs = lambda: logs
    after = (await decide(rerun, "route", STATE, QUESTIONS))["next"]
    assert (after.choice, after.confidence, after.source) == (before.choice, 0.6, "llm")
    assert rerun.client is None or rerun.client.messages == []  # no client, or never called


class SteppedCtx(StubCtx):
    """A StubCtx with the step's key claims and kept state, shared by its reruns."""

    def __init__(self, kept, **kwargs):
        super().__init__(**kwargs)
        self.kept = kept
        self.keys: dict[str, int] = {}

    def claim_key(self, key):
        n = self.keys.get(key, 0)
        self.keys[key] = n + 1
        return key if n == 0 else f"{key}~{n}"

    def load_step_state(self, name):
        return self.kept.get(name)

    def save_agent_state(self, name, state):
        self.kept[name] = json.loads(json.dumps(state))


async def test_a_rerun_gets_the_kept_typesafe_decision_without_a_call_or_charge(typesafe):
    client = typesafe(FakeTypeSafe(("REFRAME", "REVISE")))
    kept: dict = {}
    first = SteppedCtx(kept)
    before = (await decide(first, "route", STATE, QUESTIONS))["next"]
    rerun = SteppedCtx(kept)
    after = (await decide(rerun, "route", STATE, QUESTIONS))["next"]
    assert after == replace(before, attempts=0) and after.source == "typesafe"
    assert len(client.calls) == 1
    assert rerun.usage.snapshot() == {} and rerun.events == []


async def test_a_changed_state_or_a_second_decision_is_asked_again(typesafe):
    client = typesafe(FakeTypeSafe(("REFRAME", "REVISE", "REVISE")))
    kept: dict = {}
    first = SteppedCtx(kept)
    await decide(first, "route", STATE, QUESTIONS)
    # the same name twice in one step run: its own key, its own call
    second = (await decide(first, "route", STATE, QUESTIONS))["next"]
    assert set(kept) == {"decision-route", "decision-route~1"} and len(client.calls) == 2
    rerun = SteppedCtx(kept)
    changed = (await decide(rerun, "route", {"findings": ["F2"]}, QUESTIONS))["next"]
    assert len(client.calls) == 3 and changed.choice == "REVISE"
    replayed = (await decide(rerun, "route", STATE, QUESTIONS))["next"]
    assert replayed == replace(second, attempts=0)
    assert len(client.calls) == 3


async def test_a_replayed_decision_reports_no_calls(typesafe):
    typesafe(FakeTypeSafe(("REFRAME",)))
    kept: dict = {}
    assert (await decide(SteppedCtx(kept), "route", STATE, QUESTIONS))["next"].attempts == 1
    assert (await decide(SteppedCtx(kept), "route", STATE, QUESTIONS))["next"].attempts == 0


async def test_the_safe_default_is_not_kept_so_a_rerun_asks_again(typesafe):
    client = typesafe(
        FakeTypeSafe((RuntimeError("down"), RuntimeError("down"), RuntimeError("down"), "REFRAME"))
    )
    kept: dict = {}
    first = (await decide(SteppedCtx(kept), "route", STATE, QUESTIONS, max_attempts=3))["next"]
    assert first.source == "default" and kept == {}
    again = (await decide(SteppedCtx(kept), "route", STATE, QUESTIONS, max_attempts=3))["next"]
    assert (again.choice, again.source) == ("REFRAME", "typesafe") and len(client.calls) == 4
