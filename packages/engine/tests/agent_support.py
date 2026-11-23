"""Scripted fakes for the agent log tests: a model that answers from a list, and a host that can
pause on a chosen activity and keeps its agent logs in a store that outlives a run."""

import json
from collections.abc import Callable
from typing import Any

from pydantic import BaseModel

from logos_engine import AgentLimits, Finish, Reply, Tool, UsageMeter, run_agent
from logos_engine.agent import ToolCall, Usage
from logos_engine.budget import TokenBudget
from logos_engine.context import Answer, RunInterrupted

USAGE = Usage(20, 10)  # 30 tokens a call


class Q(BaseModel):
    q: str


class Out(BaseModel):
    answer: str


def step(*calls: tuple[str, dict[str, Any]], usage: Usage | None = USAGE, **kwargs: Any) -> Reply:
    """A scripted reply with these ``(tool, arguments)`` calls."""
    return Reply(
        tool_calls=tuple(
            ToolCall(id=f"c{i}", name=name, arguments=json.dumps(args))
            for i, (name, args) in enumerate(calls)
        ),
        usage=usage,
        **kwargs,
    )


def searches(count: int, start: int = 0) -> list[Reply]:
    return [step(("search", {"q": f"x{i}"})) for i in range(start, count)]


def accept(answer: str = "ok", **kwargs: Any) -> Reply:
    return step(("finish", {"answer": answer}), **kwargs)


def ask_reply() -> Reply:
    options = [{"id": "a", "label": "A"}, {"id": "b", "label": "B"}]
    return step(
        ("ask_user", {"question": "q?", "options": options, "recommended": "a", "why": "w"})
    )


class ScriptLLM:
    """Replies from a script, in order; an exception in the script is raised. It records what it
    was sent and the keyword arguments of each call."""

    max_tokens = 1  # the reply cap: small, so a forced final turn never comes early

    def __init__(self, script: list[Reply | BaseException]):
        self.script = list(script)
        self.calls = 0
        self.sent: list[list[dict[str, Any]]] = []
        self.kwargs: list[dict[str, Any]] = []

    def complete(self, messages, tools, **kwargs):
        self.calls += 1
        self.sent.append([dict(m) for m in messages])
        self.kwargs.append(kwargs)
        item = self.script.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item


class Host:
    """What ``run_agent`` needs from a run. ``pause_on(type, payload)`` is asked for every
    activity; the first time it says yes, the emit raises a pause (and never again)."""

    engine_key = "demo"
    language = "en"

    def __init__(
        self,
        llm: Any,
        logs: Any,
        pause_on: Callable[[str, dict], bool] | None = None,
    ):
        self.llm, self.logs, self.pause_on = llm, logs, pause_on
        self.budget = TokenBudget(10**9, name="stage")
        self.usage = UsageMeter(budget=self.budget)
        self.events: list[tuple[str, dict]] = []
        self.asks_used = 0

    def llm_tools(self, role):
        return self.llm

    def emit(self, activity_type, payload, summary=None):
        self.events.append((activity_type, payload))
        if self.pause_on is not None and self.pause_on(activity_type, payload):
            self.pause_on = None
            raise RunInterrupted("paused")

    def checkpoint(self):
        pass

    def agent_logs(self):
        return self.logs

    async def ask_async(self, question, options, recommended, why):
        self.asks_used += 1
        return Answer(option_id=recommended, label="A", text="", by="agent")


def at_turn(turn: int) -> Callable[[str, dict], bool]:
    """Pause when the emit of this turn's ``agent.turn`` activity comes."""
    return lambda kind, payload: kind.endswith("agent.turn") and payload["turn"] == turn


def searcher(ran: list[str] | None = None) -> Tool:
    def run(ctx, args: Q):
        if ran is not None:
            ran.append(args.q)
        return {"hits": [args.q]}

    return Tool("search", "search", Q, run)


def accepting() -> Finish:
    return Finish(Out, lambda out, trace: [])


async def go(host: Host, **overrides: Any):
    """The agent of these tests; ``overrides`` replace any argument of ``run_agent``."""
    arguments: dict[str, Any] = {
        "role": "stage",
        "system": "s",
        "task": "t",
        "tools": [searcher()],
        "finish": accepting(),
        "limits": AgentLimits(),
        "key": "a",
    }
    return await run_agent(host, "a", **(arguments | overrides))


def ops(logs: Any, key: str = "a") -> list[str]:
    return [record["op"] for record in logs.read(key)]
