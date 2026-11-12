"""What the harness does around a declared call: it checks the call's rules on the answer when
the caller does not, it gives a call the stage's limit and sends it to the client, it lets a
provider outage through unless the call is optional, and a fan-out keeps its width and its spans."""

import asyncio
import threading
import time

import pytest
from agent_support import Host, ScriptLLM, step
from pydantic import BaseModel

from logos_engine import Finish, MemoryLogStore
from logos_engine.harness import CallSpec, call
from logos_engine.harness.calls import FanOut, call_limit, fan_out
from logos_engine.harness.tool_rules import ToolRule
from logos_engine.provider import ProviderUnavailable

SHORT = ToolRule(
    "the word has at most 5 characters",
    lambda out: "too long" if len(out.word) > 5 else None,
    "use a shorter word",
)


class Word(BaseModel):
    word: str


def _plain() -> Finish:
    return Finish(Word, lambda out, trace: [])


def _spans(host, kind="call"):
    return [p for t, p in host.events if t.endswith(".span") and p["kind"] == kind]


async def test_the_rules_of_a_call_check_its_answer_when_the_caller_gives_no_check():
    llm = ScriptLLM([step(("finish", {"word": "toolong"})), step(("finish", {"word": "ok"}))])
    host = Host(llm, MemoryLogStore())
    spec = CallSpec("say_word", (SHORT,), "the word of code stands")
    result = await call(host, spec, role="stage", system="s", task="t", finish=_plain())
    assert result is not None and result.output.word == "ok" and llm.calls == 2
    retry = llm.sent[1][-1]["content"]
    assert "too long (use a shorter word)" in retry


async def test_a_call_with_no_limit_of_its_own_gets_the_stage_limit_and_the_client_gets_it():
    llm = ScriptLLM([step(("finish", {"word": "ok"}))])

    def complete(messages, tools, *, deadline_sec=None, **kwargs):
        return ScriptLLM.complete(llm, messages, tools, deadline_sec=deadline_sec, **kwargs)

    llm.complete = complete  # type: ignore[method-assign]
    host = Host(llm, MemoryLogStore())
    spec = CallSpec("say_word", (SHORT,), "the word of code stands")
    token = call_limit.set(7.0)
    try:
        await call(host, spec, role="stage", system="s", task="t", finish=_plain())
    finally:
        call_limit.reset(token)
    assert llm.kwargs[0]["deadline_sec"] == 7.0


async def test_a_provider_outage_ends_an_optional_call_in_the_words_of_code_and_no_other():
    for optional in (True, False):
        host = Host(ScriptLLM([ProviderUnavailable("down")]), MemoryLogStore())
        spec = CallSpec("say_word", (), "the word of code stands", optional=optional)
        args = {"role": "stage", "system": "s", "task": "t", "finish": _plain()}
        if optional:
            assert await call(host, spec, **args) is None
        else:
            with pytest.raises(ProviderUnavailable):
                await call(host, spec, **args)
        (span,) = _spans(host)
        assert span["result"] == "provider_unavailable"


async def test_a_call_that_runs_out_of_time_says_timeout_in_its_span():
    class Slow(ScriptLLM):
        def complete(self, messages, tools, **kwargs):
            time.sleep(0.4)
            return super().complete(messages, tools, **kwargs)

    host = Host(Slow([step(("finish", {"word": "ok"}))]), MemoryLogStore())
    spec = CallSpec("say_word", (), "the word of code stands", timeout_s=0.05)
    assert await call(host, spec, role="stage", system="s", task="t", finish=_plain()) is None
    (span,) = _spans(host)
    assert span["result"] == "timeout"
    await asyncio.sleep(0.5)  # the worker thread of the cancelled call ends


class _Counting:
    """A model that answers each item with its own word and counts calls in flight."""

    max_tokens = 1

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.flying = 0
        self.most = 0
        self.calls = 0

    def complete(self, messages, tools, **kwargs):
        with self.lock:
            self.calls += 1
            self.flying += 1
            self.most = max(self.most, self.flying)
        time.sleep(0.05)
        with self.lock:
            self.flying -= 1
        word = messages[-1]["content"]
        return step(("finish", {"word": word}))


async def test_a_fan_out_answers_every_item_in_order_and_never_runs_more_than_its_width():
    llm = _Counting()
    host = Host(llm, MemoryLogStore())
    spec = FanOut(
        CallSpec("say_word", (), "the word of code stands"),
        lambda item: {"role": "stage", "task": item, "finish": _plain(), "key": f"w-{item}"},
        concurrency=2,
    )
    items = ["a", "b", "c", "d", "e"]
    results = await fan_out(host, spec, items, system="s")
    assert [r.output.word for r in results] == items
    assert llm.most == 2
    fanned = _spans(host, "fanout")
    assert sorted(p["name"] for p in fanned) == [f"say_word[{i}]" for i in range(5)]
    assert any(p["queued_ms"] > 0 for p in fanned)


class _Saving(Host):
    """A host that keeps what a step saves, as a run's step directory does across a resume."""

    def __init__(self, llm, logs, saved: dict) -> None:
        super().__init__(llm, logs)
        self.saved = saved
        self._keys: dict[str, int] = {}

    def claim_key(self, key: str) -> str:
        count = self._keys.get(key, 0)
        self._keys[key] = count + 1
        return key if count == 0 else f"{key}~{count}"

    def save_agent_state(self, name: str, state: dict) -> None:
        self.saved[name] = state

    def load_step_state(self, name: str) -> dict | None:
        return self.saved.get(name)


async def test_a_resumed_fan_out_gives_each_item_the_share_it_had_and_calls_none_again(
    monkeypatch,
):
    from logos_engine.harness import calls as calls_module

    caps: list[int] = []
    real = calls_module.call

    async def watched(ctx, spec, **kwargs):
        caps.append(kwargs["max_tokens"])
        return await real(ctx, spec, **kwargs)

    monkeypatch.setattr(calls_module, "call", watched)
    llm, logs, saved = _Counting(), MemoryLogStore(), {}
    spec = FanOut(
        CallSpec("say_word", (), "the word of code stands"),
        lambda item: {"role": "stage", "task": item, "finish": _plain(), "key": f"w-{item}"},
    )
    first = _Saving(llm, logs, saved)
    await fan_out(first, spec, ["a", "b"], system="s")
    calls = llm.calls
    again = _Saving(llm, logs, saved)  # the rerun after a pause, with less of the budget left
    again.budget.charge(500_000_000)
    results = await fan_out(again, spec, ["a", "b"], system="s")
    assert [r.output.word for r in results] == ["a", "b"]
    assert llm.calls == calls
    assert caps[:2] == caps[2:]  # the share each item got does not move with the budget left
