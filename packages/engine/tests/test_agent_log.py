"""The agent's log: one append-only record per model call, tool call and decision. A rerun folds
it and goes on exactly where the last run stopped; the stop rules and the metrics read it too."""

import asyncio
import json

import pytest
from agent_support import (
    Host,
    Out,
    Q,
    ScriptLLM,
    accept,
    ask_reply,
    at_turn,
    go,
    ops,
    searcher,
    searches,
    step,
)

from logos_engine import (
    AgentLimits,
    Compaction,
    Finish,
    Tool,
)
from logos_engine.budget import StageCapReached, TokenBudget
from logos_engine.context import RunInterrupted
from logos_engine.host import DirectoryLogStore, MemoryLogStore
from logos_engine.provider import ProviderUnavailable


def attempt(tokens: int, bound: str | None = None) -> dict:
    """A settled attempt: reported usage (no bound), or an unreported one charged at its bound."""
    known = bound is None
    return {
        "status": "success" if known else "error",
        "tokens": tokens,
        "usage_bound": bound,
        "tokens_in": tokens * 2 // 3 if known else None,
        "tokens_out": tokens - tokens * 2 // 3 if known else None,
        "tokens_cached": 0 if known else None,
    }


# -- the exact resume ---------------------------------------------


async def test_a_pause_raised_by_the_emit_of_an_accepted_finish_returns_the_output():
    logs = MemoryLogStore()
    script = [*searches(5), accept()]
    llm = ScriptLLM(script)
    host = Host(llm, logs, pause_on=lambda t, p: t.endswith("agent.tool") and p["tool"] == "finish")
    result = await go(host)
    assert result.stopped == "finished" and result.output.answer == "ok" and llm.calls == 6

    again = ScriptLLM([])
    host.llm = again
    replay = await go(host)
    assert replay.stopped == "finished" and replay.output.answer == "ok"
    assert replay.metrics["replayed"] is True and again.calls == 0


async def test_a_pause_at_turn_4_resumes_with_only_the_remaining_model_calls():
    script = [*searches(5), accept()]
    straight = await go(Host(ScriptLLM(script), MemoryLogStore()))

    logs = MemoryLogStore()
    first = ScriptLLM(script)
    host = Host(first, logs, pause_on=at_turn(4))
    with pytest.raises(RunInterrupted):
        await go(host)
    assert first.calls == 4 and ops(logs)[-1] == "suspend"

    rest = ScriptLLM(script[4:])
    host.llm = rest
    result = await go(host)
    assert result.stopped == "finished" and result.metrics["resumed"] is True
    assert rest.calls == 2  # turn 5 and the finish: nothing is asked twice
    assert [(c.turn, c.tool) for c in result.trace.calls] == [
        (c.turn, c.tool) for c in straight.trace.calls
    ]
    chats = [r for r in logs.read("a") if r["op"] == "chat"]
    assert [r["turn"] for r in chats] == [1, 2, 3, 4, 5, 6]  # every call is in the log once
    assert "resume" in ops(logs)


class Folding(ScriptLLM):
    """A script that also answers the call that summarises folded turns, and records the
    messages of the agent's own calls."""

    def __init__(self, script):
        super().__init__(script)
        self.main: list[list[dict]] = []

    def complete(self, messages, tools, **kwargs):
        if "fold the earlier turns" in messages[0]["content"]:
            return step(("finish", SUMMARY))
        self.main.append([dict(m) for m in messages])
        return super().complete(messages, tools, **kwargs)


SUMMARY = {
    "tried": ["searched x0"],
    "results": [],
    "assumptions": [],
    "open_items": [],
    "questions_for_researcher": [],
}
FOLD = Compaction(window_tokens=60, threshold=0.5, keep_turns=2)


async def test_a_resume_after_a_compaction_sends_the_messages_an_uninterrupted_run_sends():
    script = [*searches(8), accept()]
    straight_llm = Folding(script)
    await go(Host(straight_llm, MemoryLogStore()), compaction=FOLD)
    # the 7th call comes after compactions: its context is shorter than 2 + 2 per turn before it
    assert len(straight_llm.main[6]) < 2 + 2 * 6

    logs = MemoryLogStore()
    first = Folding(script)
    host = Host(first, logs, pause_on=at_turn(6))
    with pytest.raises(RunInterrupted):
        await go(host, compaction=FOLD)
    assert "compact" in ops(logs)

    rest = Folding(script[6:])
    host.llm = rest
    result = await go(host, compaction=FOLD)
    assert result.stopped == "finished" and result.metrics["compactions"] >= 1
    assert rest.main[0] == straight_llm.main[6]


class BrokenFold(Folding):
    """The call that summarises folded turns never gives a valid summary."""

    def complete(self, messages, tools, **kwargs):
        if "fold the earlier turns" in messages[0]["content"]:
            return step(("finish", {"tried": "not a list"}))
        return super().complete(messages, tools, **kwargs)


@pytest.mark.parametrize(("llm_class", "failed"), [(BrokenFold, True), (Folding, False)])
async def test_a_summary_that_fails_leaves_the_session_going_on_unfolded(llm_class, failed):
    logs = MemoryLogStore()
    result = await go(Host(llm_class([*searches(8), accept()]), logs), compaction=FOLD)
    assert result.stopped == "finished" and result.output.answer == "ok"
    assert ("compact_failed" in ops(logs)) is failed
    assert ops(logs).count("compact_failed") <= 1  # no summary is tried again after a failure
    assert (result.metrics["compactions"] == 0) is failed


async def test_an_answered_ask_and_a_pause_at_the_done_event_replay_with_no_model_call():
    logs = MemoryLogStore()
    llm = ScriptLLM([searches(1)[0], ask_reply(), *searches(4, 1), accept()])
    host = Host(llm, logs, pause_on=lambda t, p: t.endswith("agent.done"))
    result = await go(host, ask_user=True)
    assert result.stopped == "finished" and llm.calls == 6 and host.asks_used == 1

    host.asks_used = 0  # a new run context knows nothing of the first
    again = ScriptLLM([])
    host.llm = again
    replay = await go(host, ask_user=True)
    assert replay.stopped == "finished" and replay.metrics["replayed"] is True
    assert again.calls == 0 and host.asks_used == 1


# -- a process that dies, a tool that mutates ---------------------------------------------------


async def test_a_torn_last_line_is_dropped_and_only_that_call_runs_again(tmp_path):
    store = DirectoryLogStore(tmp_path)
    ran: list[str] = []
    tools = [searcher(ran)]
    host = Host(ScriptLLM([*searches(3), accept()]), store, pause_on=at_turn(3))
    with pytest.raises(RunInterrupted):
        await go(host, tools=tools)
    file = next(tmp_path.glob("agent-*.log.jsonl"))
    lines = file.read_text(encoding="utf-8").splitlines()
    cut = max(i for i, line in enumerate(lines) if '"op":"tool"' in line)
    # as after a kill -9: the last tool record is half written, nothing follows it
    file.write_text("\n".join(lines[:cut]) + "\n" + lines[cut][:40], encoding="utf-8")
    assert [r["op"] for r in store.read("a")] == [json.loads(line)["op"] for line in lines[:cut]]

    rest = ScriptLLM([accept()])
    host.llm = rest
    result = await go(host, tools=tools)
    assert result.stopped == "finished" and result.metrics["resumed"] is True
    assert rest.calls == 1  # the model call of turn 3 was logged; only turn 4 is new
    assert ran == ["x0", "x1", "x2", "x2"]  # the tool call without a record ran once more
    assert store.read("a")[-1]["op"] == "done"  # records after the cut line are read
    again = ScriptLLM([])
    host.llm = again
    assert (await go(host, tools=tools)).metrics["replayed"] is True and again.calls == 0


@pytest.mark.parametrize(("mutates", "times"), [(True, 1), (False, 2)])
async def test_a_mutating_tool_cut_by_an_interrupt_is_not_run_again(mutates, times):
    ran: list[str] = []

    def write(ctx, args: Q):
        ran.append(args.q)
        if len(ran) == 1:
            raise RunInterrupted("the run stopped while the tool worked")
        return {"written": args.q}

    tools = [Tool("write", "w", Q, write, mutates=mutates)]
    logs = MemoryLogStore()
    host = Host(ScriptLLM([step(("write", {"q": "row"}))]), logs)
    with pytest.raises(RunInterrupted):
        await go(host, tools=tools)

    rest = ScriptLLM([accept()])
    host.llm = rest
    result = await go(host, tools=tools)
    assert result.stopped == "finished" and len(ran) == times
    told = [m for m in rest.sent[0] if m["role"] == "tool"][-1]["content"]
    if mutates:
        assert "outcome unknown" in told  # the model checks the state before it calls again
    else:
        assert "written" in told


# -- when a log is resumed ----------------------------------------------------------------------


@pytest.mark.parametrize(
    "change",
    [
        {"system": "another system prompt"},
        {"task": "another task"},
        {"tools": [Tool("search", "a different description", Q, lambda ctx, a: {})]},
        {"tools": [Tool("search", "search", Out, lambda ctx, a: {})]},
    ],
)
async def test_changed_inputs_start_a_fresh_segment_in_the_same_log(change):
    logs = MemoryLogStore()
    script = [*searches(3), accept()]
    host = Host(ScriptLLM(script), logs, pause_on=at_turn(2))
    with pytest.raises(RunInterrupted):
        await go(host)

    fresh = ScriptLLM(script)
    host.llm = fresh
    result = await go(host, **change)
    assert result.stopped == "finished" and result.metrics["resumed"] is False
    assert fresh.calls == 4  # nothing of the first segment is reused
    assert ops(logs).count("invoke_agent") == 2 and ops(logs).count("resume") == 0


async def test_a_logged_answer_replays_without_running_its_check_again():
    checks: list[str] = []

    def check(out: Out, trace) -> list[str]:  # a check with state: it accepts the 2nd try
        checks.append(out.answer)
        return [] if len(checks) > 1 else ["try again"]

    logs = MemoryLogStore()
    finish = Finish(Out, check)
    first = await go(Host(ScriptLLM([accept("a"), accept("a")]), logs), finish=finish)
    assert first.stopped == "finished" and checks == ["a", "a"]

    none = ScriptLLM([])
    replay = await go(Host(none, logs), finish=Finish(Out, check))
    assert replay.output == Out(answer="a") and replay.metrics["replayed"] is True
    assert none.calls == 0 and checks == ["a", "a"]  # the check did not run again


async def test_a_log_of_another_version_is_not_folded():
    logs = MemoryLogStore()
    await go(Host(ScriptLLM([accept("old")]), logs))
    logs.logs["a"] = [{**r, "v": 1} if r["op"] == "invoke_agent" else r for r in logs.read("a")]
    llm = ScriptLLM([accept("new")])
    result = await go(Host(llm, logs))
    assert result.output.answer == "new" and llm.calls == 1


async def test_a_run_that_stopped_at_a_limit_ends_the_same_way_without_a_call():
    logs = MemoryLogStore()
    first = await go(Host(ScriptLLM(searches(2)), logs), limits=AgentLimits(max_turns=2))
    assert first.stopped == "turns"

    none = ScriptLLM([])
    again = await go(Host(none, logs), limits=AgentLimits(max_turns=2))
    assert (again.stopped, again.reason) == ("turns", first.reason)
    assert none.calls == 0 and again.metrics["replayed"] is True
    assert len(again.trace.calls) == 2


async def test_a_stopped_run_replays_the_answers_its_check_rejected_with_their_problems():
    checks: list[str] = []

    def check(out: Out, trace) -> list[str]:  # rejects every answer, with its own problems
        checks.append(out.answer)
        return [f"{out.answer} is wrong"] * len(checks)

    logs = MemoryLogStore()
    script = [accept("a"), accept("b")]
    first = await go(
        Host(ScriptLLM(script), logs), finish=Finish(Out, check), limits=AgentLimits(max_turns=2)
    )
    assert first.output is None and first.rejected == [] and checks == ["a", "b"]

    none = ScriptLLM([])
    again = await go(Host(none, logs), finish=Finish(Out, check), limits=AgentLimits(max_turns=2))
    assert again.metrics["replayed"] is True and none.calls == 0 and checks == ["a", "b"]
    assert again.rejected == [
        (Out(answer="a"), ["a is wrong"]),
        (Out(answer="b"), ["b is wrong", "b is wrong"]),
    ]


async def test_a_cancelled_agent_suspends_and_a_rerun_continues_it():
    class Cancelling(ScriptLLM):
        def complete(self, messages, tools, **kwargs):
            if self.calls == 1:
                raise asyncio.CancelledError
            return super().complete(messages, tools, **kwargs)

    logs = MemoryLogStore()
    with pytest.raises(asyncio.CancelledError):
        await go(Host(Cancelling(searches(1)), logs))
    assert ops(logs)[-1] == "suspend"
    llm = ScriptLLM([accept()])
    result = await go(Host(llm, logs))
    assert result.stopped == "finished" and result.metrics["resumed"] is True and llm.calls == 1


# -- failures of the model call -----------------------------------------------------------------


async def test_a_failed_model_call_ends_the_agent_and_charges_its_attempts():
    boom = RuntimeError("gateway exploded")
    boom.attempts = (attempt(30), attempt(100, "max_tokens"))
    logs = MemoryLogStore()
    host = Host(ScriptLLM([searches(1)[0], boom]), logs)
    result = await go(host)
    assert result.stopped == "error" and "gateway exploded" in result.reason
    assert host.usage.total == 30 + 30 + 100  # turn 1, then both attempts of the failed call
    failed = [r for r in logs.read("a") if r["op"] == "call_failed"]
    assert [(r["turn"], r["charged"]) for r in failed] == [(2, 130)]
    done = logs.read("a")[-1]
    assert done["op"] == "done" and done["stopped"] == "error" and done["tokens"] == 160


async def test_a_provider_outage_propagates_charges_its_attempts_and_a_rerun_continues():
    down = ProviderUnavailable("503 for 30 minutes")
    down.attempts = (attempt(100, "max_tokens"), attempt(100, "max_tokens"))
    logs = MemoryLogStore()
    host = Host(ScriptLLM([searches(1)[0], down]), logs)
    with pytest.raises(ProviderUnavailable):
        await go(host)
    assert host.usage.total == 30 + 200
    assert ops(logs)[-2:] == ["call_failed", "suspend"]

    rest = ScriptLLM([accept()])
    host.llm = rest
    result = await go(host, limits=AgentLimits(max_tokens=300))
    assert result.stopped == "finished" and result.metrics["resumed"] is True
    assert rest.calls == 1  # the first turn is not asked again


async def test_the_agent_budget_of_a_resumed_run_starts_at_the_tokens_already_logged():
    limits = AgentLimits(max_tokens=130)
    script = searches(8)
    logs = MemoryLogStore()
    host = Host(ScriptLLM(script), logs, pause_on=at_turn(2))
    with pytest.raises(RunInterrupted):
        await go(host, limits=limits)  # two calls: 60 tokens

    rest = ScriptLLM(script[2:])
    host.llm = rest
    result = await go(host, limits=limits)
    # 60 logged + 30 per call: the cap of 130 is the total of the task, not of this segment
    assert result.stopped == "tokens" and rest.calls == 3
    assert logs.read("a")[-1]["tokens"] == 150


async def test_a_spent_stage_budget_on_resume_raises_instead_of_ending_the_agent():
    logs = MemoryLogStore()
    host = Host(ScriptLLM(searches(3)), logs, pause_on=at_turn(1))
    with pytest.raises(RunInterrupted):
        await go(host)
    host.budget = TokenBudget(30, name="stage")
    host.budget.charge(30)
    host.llm = ScriptLLM([])
    with pytest.raises(StageCapReached):
        await go(host)
