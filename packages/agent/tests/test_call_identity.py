"""A question callback keeps the SDK call identity across approval and resume."""

import asyncio

import pytest
from agents.exceptions import UserError
from agents.testing import ScriptedModel, assistant_message, function_call

from logos_agent import (
    CellDisclosure,
    MemoryRecord,
    MemorySeal,
    Mode,
    Option,
    Runtime,
    answer_of,
    call_identity,
    tool,
)

OPTIONS = [
    {"label": "yes", "consequence": "continue", "recommended": True},
    {"label": "no", "consequence": "stop", "recommended": False},
]


def _runtime(model, tools, record):
    return Runtime(
        model=model,
        tools=tools,
        instructions="ask",
        record=record,
        seal=MemorySeal(),
        disclosure=CellDisclosure(),
        mode=Mode.GUIDED,
    )


async def test_call_identity_matches_in_guard_and_tool_across_saved_resume():
    observed = {"guard": [], "tool": []}

    def ask_gate(_arguments):
        observed["guard"].append(call_identity())
        return None

    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=False,
        asks=ask_gate,
        words=["response"],
        title="Ask",
    )
    def ask(question: str, options: list[Option]):
        observed["tool"].append(call_identity())
        return answer_of()

    model = ScriptedModel(
        [
            [function_call("ask", {"question": "continue?", "options": OPTIONS}, call_id="q")],
            [assistant_message("done")],
        ]
    )
    record = MemoryRecord()
    waiting = await _runtime(model, [ask], record).run("start")
    assert waiting.state is not None
    assert call_identity() is None
    assert observed["guard"] and all(item is not None for item in observed["guard"])
    assert len({(item.turn_id, item.call_id) for item in observed["guard"]}) == 1
    guarded = observed["guard"][0]
    assert guarded.call_id == "q"

    restored = _runtime(model, [ask], record)
    done = await restored.resume(
        waiting.state, answers={"q": {"response": "choose", "text": "yes"}}
    )
    assert done.status == "done"
    assert len(observed["tool"]) == 1
    assert observed["tool"][0] == guarded
    assert call_identity() is None


async def test_call_identity_is_isolated_when_a_tool_raises():
    seen = []

    @tool(reads_outcome=False, changes_data=False, decision=False)
    def fail():
        seen.append(call_identity())
        raise ValueError("expected test failure")

    model = ScriptedModel(
        [[function_call("fail", {}, call_id="bad")], [assistant_message("handled")]]
    )
    done = await _runtime(model, [fail], MemoryRecord()).run("start")
    assert done.status == "done"
    assert seen and seen[0] is not None and seen[0].call_id == "bad"
    assert call_identity() is None


async def test_guard_exception_clears_identity_and_independent_turns_get_new_identity():
    guard_seen = []

    def broken_guard(_arguments):
        guard_seen.append(call_identity())
        raise ValueError("expected guard failure")

    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=False,
        asks=broken_guard,
        words=["response"],
        title="Ask",
    )
    def guarded(question: str, options: list[Option]):
        return answer_of()

    with pytest.raises(UserError, match="expected guard failure"):
        await _runtime(
            ScriptedModel(
                [[function_call("guarded", {"question": "same", "options": OPTIONS}, call_id="q")]]
            ),
            [guarded],
            MemoryRecord(),
        ).run("first")
    assert guard_seen and guard_seen[0] is not None
    assert call_identity() is None

    observed = []

    @tool(reads_outcome=False, changes_data=False, decision=False)
    def inspect():
        observed.append(call_identity())
        return "ok"

    for prompt in ("same", "same"):
        model = ScriptedModel(
            [
                [function_call("inspect", {"prompt": prompt}, call_id="q")],
                [assistant_message("done")],
            ]
        )
        result = await _runtime(model, [inspect], MemoryRecord()).run(prompt)
        assert result.status == "done"
        assert call_identity() is None
    assert len(observed) == 2
    assert all(identity is not None and identity.call_id == "q" for identity in observed)
    assert observed[0].turn_id != observed[1].turn_id


async def test_concurrent_runtime_calls_keep_context_identity_isolated_across_awaits():
    observed = []

    @tool(reads_outcome=False, changes_data=False, decision=False)
    async def inspect(label: str):
        before = call_identity()
        await asyncio.sleep(0)
        after = call_identity()
        observed.append((label, before, after))
        return "ok"

    async def run(label):
        model = ScriptedModel(
            [
                [function_call("inspect", {"label": label}, call_id=label)],
                [assistant_message("done")],
            ]
        )
        result = await _runtime(model, [inspect], MemoryRecord()).run(label)
        assert result.status == "done"
        assert call_identity() is None

    await asyncio.gather(run("first"), run("second"))
    assert len(observed) == 2
    by_label = {label: (before, after) for label, before, after in observed}
    assert set(by_label) == {"first", "second"}
    for before, after in by_label.values():
        assert before is not None and before == after
    assert by_label["first"][0] != by_label["second"][0]
