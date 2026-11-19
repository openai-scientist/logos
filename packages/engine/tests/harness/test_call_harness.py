"""What the harness does around a declared call: the call's rules check its answer, and a resumed
fan-out calls no item again."""

import threading
import time

from agent_support import Host, ScriptLLM, step
from pydantic import BaseModel

from logos_engine import Finish, MemoryLogStore
from logos_engine.harness import CallSpec, call
from logos_engine.harness.calls import FanOut, fan_out
from logos_engine.harness.tool_rules import ToolRule

SHORT = ToolRule(
    "the word has at most 5 characters",
    lambda out: "too long" if len(out.word) > 5 else None,
    "use a shorter word",
)


class Word(BaseModel):
    word: str


def _plain() -> Finish:
    return Finish(Word, lambda out, trace: [])


async def test_the_rules_of_a_call_check_its_answer_when_the_caller_gives_no_check():
    llm = ScriptLLM([step(("finish", {"word": "toolong"})), step(("finish", {"word": "ok"}))])
    host = Host(llm, MemoryLogStore())
    spec = CallSpec("say_word", (SHORT,), "the word of code stands")
    result = await call(host, spec, role="stage", system="s", task="t", finish=_plain())
    assert result is not None and result.output.word == "ok" and llm.calls == 2
    retry = llm.sent[1][-1]["content"]
    assert "too long (use a shorter word)" in retry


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
