"""A declared call: its system prompt holds the rules word for word, the same list can check the
answer, and every call emits one event with the check, the fallback, the timeout and the time."""

import asyncio

from agent_support import Host, ScriptLLM, step
from pydantic import BaseModel

from logos_engine import Finish, MemoryLogStore
from logos_engine.harness import Budgets, CallSpec, call, system_of
from logos_engine.harness.tool_rules import ACCEPTED, ToolRule, violations
from logos_engine.provider import ServiceUnavailable

SHORT = ToolRule(
    "the word has at most 5 characters",
    lambda s: "too long" if len(s) > 5 else None,
    "use a shorter word",
)
SPEC = CallSpec("say_word", (SHORT,), "the word of code stands", timeout_s=None)


class Word(BaseModel):
    word: str


def _finish():
    def validate(args, trace):
        found = violations((SHORT,), args["word"])
        return (None, [p for _, p in found]) if found else (Word(**args), [])

    return Finish(Word, lambda o, t: [], validate=validate)


def _events(host):
    return [p for kind, p in host.events if kind.endswith("agent.call")]


def test_the_system_prompt_holds_every_rule_word_for_word():
    text = system_of(SPEC, "Say one word.")
    assert text.startswith("Say one word.") and f"- {SHORT.text}" in text


def test_budgets_are_open_until_set():
    assert Budgets().call_s is None and Budgets(call_s=3).call_s == 3


async def test_an_answer_that_passes_is_returned_and_the_event_says_accepted():
    host = Host(ScriptLLM([step(("finish", {"word": "ok"}))]), MemoryLogStore())
    result = await call(host, SPEC, role="stage", system="s", task="t", finish=_finish())
    assert result is not None and result.output.word == "ok"
    (event,) = _events(host)
    assert event["check"] == ACCEPTED and event["fallback"] is False
    assert event["timeout"] is False and event["call"] == "say_word" and event["ms"] >= 0


async def test_a_call_no_model_answers_gives_none_and_the_event_says_fallback():
    host = Host(ScriptLLM([ServiceUnavailable("down")]), MemoryLogStore())
    assert await call(host, SPEC, role="stage", system="s", task="t", finish=_finish()) is None
    (event,) = _events(host)
    assert event["fallback"] is True and event["check"] != ACCEPTED and event["timeout"] is False


async def test_a_call_that_runs_out_of_time_gives_none_and_the_event_says_timeout():
    class Slow(ScriptLLM):
        def complete(self, messages, tools, **kwargs):
            import time

            time.sleep(0.5)
            return super().complete(messages, tools, **kwargs)

    host = Host(Slow([step(("finish", {"word": "ok"}))]), MemoryLogStore())
    slow = CallSpec("say_word", (SHORT,), "the word of code stands", timeout_s=0.05)
    assert await call(host, slow, role="stage", system="s", task="t", finish=_finish()) is None
    (event,) = _events(host)
    assert event["timeout"] is True and event["fallback"] is True
    await asyncio.sleep(0.6)  # the worker thread of the cancelled call ends


async def test_a_whole_call_returns_a_rejected_result_with_its_trace():
    long = step(("finish", {"word": "toolong"}))
    host = Host(ScriptLLM([long, long, long]), MemoryLogStore())
    result = await call(
        host, SPEC, role="stage", system="s", task="t", finish=_finish(), repairs=1, whole=True
    )
    assert result is not None and result.output is None and result.trace.rejections
    (event,) = _events(host)
    assert event["fallback"] is True


async def test_a_whole_call_returns_the_failed_model_as_run_call_does():
    host = Host(ScriptLLM([ServiceUnavailable("down")]), MemoryLogStore())
    result = await call(
        host, SPEC, role="stage", system="s", task="t", finish=_finish(), whole=True
    )
    assert result is not None and result.output is None and result.stopped == "error"
    (event,) = _events(host)
    assert event["fallback"] is True
