"""Agent loop rules: final turn, budget, truncation, repeats, provider outage."""

import json
from typing import Any

import pytest
from pydantic import BaseModel

from logos_engine import AgentLimits, Finish, Reply, Tool, UsageMeter, run_agent
from logos_engine.agent import Usage
from logos_engine.budget import TokenBudget
from logos_engine.llm import reply_from_body
from logos_engine.provider import ProviderUnavailable
from logos_engine.testing import tool_reply


class Q(BaseModel):
    query: str


class Ids(BaseModel):
    ids: list[str]


FINISH = Finish(Ids, lambda out, trace: [])
FINISH_CALL = ("finish", {"ids": []})
SEARCH = ("search", {"query": "x"})


class Client:
    """Accepts ``tool_choice`` and ``metered`` like the shared client; records each request."""

    max_tokens = 500

    def __init__(self, replies: list[Reply | Exception]):
        self.replies = replies
        self.requests: list[dict[str, Any]] = []

    def complete(self, messages, tools, *, tool_choice="required", metered=True):
        self.requests.append(
            {
                "messages": [dict(m) for m in messages],
                "tools": [t["function"]["name"] for t in tools],
                "tool_choice": tool_choice,
                "metered": metered,
            }
        )
        reply = self.replies[min(len(self.requests) - 1, len(self.replies) - 1)]
        if isinstance(reply, Exception):
            raise reply
        return reply


class PlainClient:
    """No ``tool_choice`` or ``metered`` keyword."""

    def __init__(self, replies):
        self.replies = replies
        self.tools: list[list[str]] = []

    def complete(self, messages, tools):
        self.tools.append([t["function"]["name"] for t in tools])
        return self.replies[min(len(self.tools) - 1, len(self.replies) - 1)]


class Ctx:
    engine_key = "demo"

    def __init__(self, client):
        self.client = client
        self.budget = TokenBudget(10**9, name="stage")
        self.usage = UsageMeter(budget=self.budget)
        self.events: list[tuple[str, dict]] = []

    def llm_tools(self, role):
        return self.client

    def emit(self, activity_type, payload, summary=None):
        self.events.append((activity_type, payload))

    def checkpoint(self):
        pass


def make_tools(counter: list | None = None, big: int = 0):
    def search(ctx, args: Q):
        if counter is not None:
            counter.append(args.query)
        return {"text": "z" * big} if big else {"hits": []}

    return [Tool("search", "search", Q, search)]


async def go(ctx, limits=None, tools=None):
    return await run_agent(
        ctx,
        "picker",
        role="stage",
        system="s",
        task="t",
        tools=tools or make_tools(),
        finish=FINISH,
        limits=limits or AgentLimits(),
    )


async def test_projection_forces_a_final_finish_only_turn():
    client = Client(
        [
            tool_reply(SEARCH, usage=(300, 100)),
            tool_reply(SEARCH, usage=(300, 100)),
            tool_reply(FINISH_CALL),
        ]
    )
    result = await go(Ctx(client), AgentLimits(max_tokens=1000))
    assert result.stopped == "finished"
    assert client.requests[0]["tools"] == ["search", "finish"]
    last = client.requests[-1]
    assert last["tools"] == ["finish"]
    assert last["tool_choice"] == {"type": "function", "function": {"name": "finish"}}
    assert last["messages"][-1]["content"].startswith("Budget nearly used")


async def test_final_turn_without_tool_choice_support_sends_finish_alone():
    client = PlainClient([tool_reply(FINISH_CALL)])
    result = await go(Ctx(client), AgentLimits(max_tokens=100))
    assert result.stopped == "finished"
    assert client.tools == [["finish"]]


async def test_finish_on_the_turn_past_the_budget_is_accepted():
    client = Client([tool_reply(FINISH_CALL, usage=(300, 300))])
    result = await go(Ctx(client), AgentLimits(max_tokens=100))
    assert result.stopped == "finished" and result.output.ids == []


async def test_turn_past_budget_without_finish_stops_tokens():
    ran: list = []
    client = Client([tool_reply(SEARCH, usage=(300, 300))])
    result = await go(Ctx(client), AgentLimits(max_tokens=100), make_tools(ran))
    assert result.stopped == "tokens" and result.output is None
    assert ran == []  # nothing but finish runs once the budget is gone


async def test_last_turn_is_a_final_turn():
    client = Client([tool_reply(SEARCH), tool_reply(FINISH_CALL)])
    result = await go(Ctx(client), AgentLimits(max_turns=2))
    assert result.stopped == "finished"
    assert [r["tools"] for r in client.requests] == [["search", "finish"], ["finish"]]


async def test_long_tool_result_is_truncated_with_marker():
    client = Client([tool_reply(SEARCH), tool_reply(FINISH_CALL)])
    await go(Ctx(client), AgentLimits(max_result_chars=100), make_tools(big=500))
    content = [m for m in client.requests[1]["messages"] if m["role"] == "tool"][0]["content"]
    assert "… [truncated: " in content and content.endswith("ask for a smaller part]")
    assert len(content) < 200


async def test_identical_call_is_not_run_twice():
    ran: list = []
    client = Client(
        [
            tool_reply(("search", {"query": "x"}), ("search", {"query": "x"})),
            tool_reply(FINISH_CALL),
        ]
    )
    await go(Ctx(client), tools=make_tools(ran))
    assert ran == ["x"]
    tool_msgs = [m for m in client.requests[1]["messages"] if m["role"] == "tool"]
    assert json.loads(tool_msgs[1]["content"]) == {
        "repeated": "same call as turn 1; its result is above"
    }


async def test_provider_unavailable_propagates():
    ctx = Ctx(Client([ProviderUnavailable("503")]))
    with pytest.raises(ProviderUnavailable):
        await go(ctx)


async def test_other_client_errors_still_stop_error():
    result = await go(Ctx(Client([RuntimeError("boom")])))
    assert result.stopped == "error"


async def test_turn_event_is_emitted():
    ctx = Ctx(Client([tool_reply(SEARCH, usage=(7, 3)), tool_reply(FINISH_CALL)]))
    await go(ctx)
    turns = [p for t, p in ctx.events if t == "demo.agent.turn"]
    assert len(turns) == 2
    assert turns[0]["agent"] == "picker" and turns[0]["turn"] == 1
    assert turns[0]["prompt_tokens"] == 7 and turns[0]["completion_tokens"] == 3
    assert turns[0]["tools"] == ["search"] and turns[0]["result_chars"] > 0
    assert turns[1]["tools"] == ["finish"]


async def test_metered_false_is_passed_when_supported():
    client = Client([tool_reply(FINISH_CALL)])
    await go(Ctx(client))
    assert client.requests[0]["metered"] is False


async def test_unknown_usage_is_still_charged():
    ctx = Ctx(Client([tool_reply(FINISH_CALL, usage=None)]))
    await go(ctx)
    assert ctx.usage.snapshot()["stage"] == {
        "input_tokens": 0,
        "output_tokens": 500,
        "cached_tokens": 0,
    }


def test_usage_has_cached_tokens_default_none():
    assert Usage(1, 2).cached_tokens is None
    assert Usage(1, 2, 3).cached_tokens == 3


@pytest.mark.parametrize(
    ("usage_block", "expected"),
    [
        ({"prompt_tokens": 7, "completion_tokens": 3}, None),
        (
            {
                "prompt_tokens": 7,
                "completion_tokens": 3,
                "prompt_tokens_details": {"cached_tokens": 0},
            },
            0,
        ),
        (
            {
                "prompt_tokens": 7,
                "completion_tokens": 3,
                "prompt_tokens_details": {"cached_tokens": 5},
            },
            5,
        ),
    ],
)
async def test_turn_event_reports_cached_tokens_as_the_provider_gave_them(usage_block, expected):
    body = {
        "choices": [
            {
                "message": {
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "c1",
                            "type": "function",
                            "function": {"name": "finish", "arguments": json.dumps({"ids": []})},
                        }
                    ],
                }
            }
        ],
        "usage": usage_block,
    }
    reply = reply_from_body(body)
    assert reply.usage is not None and reply.usage.cached_tokens == expected
    ctx = Ctx(Client([reply]))
    await go(ctx)
    turn = next(p for t, p in ctx.events if t == "demo.agent.turn")
    done = next(p for t, p in ctx.events if t == "demo.agent.done")
    assert turn["cached_tokens"] == expected
    assert done["cached_tokens"] == expected
