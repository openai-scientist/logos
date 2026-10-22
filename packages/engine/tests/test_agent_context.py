"""Context clearing: old tool results leave the prompt, stay readable by id, and a resume rebuilds
exactly the same messages."""

import json

import pytest
from agent_support import Host, Out, Q, ScriptLLM, accept, at_turn, go, step

from logos_engine import Finish, Tool
from logos_engine.agent import ContextPolicy, Usage
from logos_engine.context import RunInterrupted
from logos_engine.host import MemoryLogStore

POLICY = ContextPolicy(clear_over=2000, keep_turns=1)
PAGE = "x" * 4000


def reply(turn: int, *calls):
    """A reply whose reported prompt grows by 1000 tokens a turn (turn counts from 1)."""
    return step(*calls, usage=Usage(1000 * turn - 900, 10))


def script():
    return [
        reply(1, ("read", {"q": "d0"}), ("note", {"q": "keep me"})),
        reply(2, ("read", {"q": "d1"}), ("finish", {"answer": ""})),  # the finish is rejected
        reply(3, ("read", {"q": "d2"})),
        reply(4, ("recall", {"id": "r1.0"})),
        reply(5, ("read", {"q": "d0"})),  # the same call as turn 1, whose result is cleared by now
        reply(6, ("finish", {"answer": "done"})),
    ]


def tools(ran: list[str]):
    def read(ctx, args: Q):
        ran.append(args.q)
        return PAGE

    return [
        Tool("read", "read a page", Q, read),
        Tool("note", "keep a note", Q, lambda ctx, args: {"noted": args.q}, keep=True),
    ]


FINISH = Finish(Out, lambda out, trace: [] if out.answer else ["the answer is empty"])


async def test_old_results_become_stored_ids_and_recall_returns_them_without_running_the_tool():
    ran: list[str] = []
    logs = MemoryLogStore()
    llm = ScriptLLM(script())
    result = await go(Host(llm, logs), tools=tools(ran), finish=FINISH, context=POLICY)
    assert result.stopped == "finished" and ran == ["d0", "d1", "d2"]  # recall ran no tool
    assert result.metrics["recalls"] == 1 and result.metrics["cleared"] >= 2

    cleared = {i for r in logs.read("a") if r["op"] == "clear" for i in r["ids"]}
    assert {"r1.0", "r2.0"} <= cleared
    # a rejected finish and a keep=True tool are never cleared
    assert "r1.1" not in cleared and "r2.1" not in cleared

    # turn 5 saw the recalled page in full
    assert PAGE in llm.sent[4][-1]["content"]
    # the last request: the old pages are notes, the kept and rejected results are whole
    last = llm.sent[-1]
    stored = [m["content"] for m in last if m["role"] == "tool" and '"stored"' in m["content"]]
    assert stored and all(PAGE not in text for text in stored)
    first = json.loads(stored[0])
    assert first["stored"] == "r1.0" and first["tool"] == "read" and first["chars"] == 4000
    assert "recall" in first["note"]
    results = [m["content"] for m in last if m["role"] == "tool"]
    assert any('"noted": "keep me"' in text for text in results)
    assert any('"accepted": false' in text and "the answer is empty" in text for text in results)


async def test_a_repeated_call_whose_result_was_cleared_returns_the_stored_note():
    llm = ScriptLLM(script())
    await go(Host(llm, MemoryLogStore()), tools=tools([]), finish=FINISH, context=POLICY)
    repeated = llm.sent[5][-1]  # the answer to turn 5's read of d0: asked again after clearing
    assert repeated["role"] == "tool"
    note = json.loads(repeated["content"])
    assert note["stored"] == "r1.0" and "see above" not in repeated["content"]


async def test_recall_of_an_unknown_id_is_an_error_the_model_can_read():
    llm = ScriptLLM([step(("recall", {"id": "r9.9"})), accept()])
    await go(Host(llm, MemoryLogStore()), tools=tools([]), context=POLICY)
    assert "no stored result" in llm.sent[1][-1]["content"]


async def test_a_resume_rebuilds_the_same_requests_as_a_straight_run():
    straight_logs = MemoryLogStore()
    await go(
        Host(ScriptLLM(script()), straight_logs), tools=tools([]), finish=FINISH, context=POLICY
    )

    logs = MemoryLogStore()
    host = Host(ScriptLLM(script()), logs, pause_on=at_turn(4))
    with pytest.raises(RunInterrupted):
        await go(host, tools=tools([]), finish=FINISH, context=POLICY)
    assert any(r["op"] == "clear" for r in logs.read("a"))  # the clearing happened before the pause
    rest = ScriptLLM(script()[4:])
    host.llm = rest
    await go(host, tools=tools([]), finish=FINISH, context=POLICY)

    def shas(store):
        return [r["request_sha"] for r in store.read("a") if r["op"] == "chat"]

    assert rest.calls == 2 and len(shas(logs)) == 6
    assert shas(logs) == shas(straight_logs)  # turn by turn, the model is sent the same bytes


async def test_nothing_is_cleared_and_there_is_no_recall_tool_by_default():
    logs = MemoryLogStore()
    llm = ScriptLLM(script())
    result = await go(Host(llm, logs), tools=tools([]), finish=FINISH, context=ContextPolicy())
    assert "recall" not in logs.read("a")[0]["tools"]
    assert result.metrics["cleared"] == 0 and not any(r["op"] == "clear" for r in logs.read("a"))
    assert PAGE in json.dumps(llm.sent[-1][2:6])  # the first page is still in the last request
