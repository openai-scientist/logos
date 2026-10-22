"""The agent's log: one append-only record per model call, tool call and decision. A rerun folds
it and goes on exactly where the last run stopped; the stop rules and the metrics read it too."""

import asyncio
import dataclasses
import json

import pytest
from agent_support import (
    USAGE,
    Host,
    Out,
    Q,
    ScriptLLM,
    accept,
    accepting,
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
    AgentObserver,
    Finish,
    Reply,
    Tool,
    UsageMeter,
    observe,
    run_agent_blocking,
)
from logos_engine import loop_rules as rules
from logos_engine.agent import ToolCall, Usage
from logos_engine.budget import StageCapReached, TokenBudget
from logos_engine.context import RunInterrupted
from logos_engine.host import DirectoryLogStore, MemoryLogStore, StandaloneHost
from logos_engine.provider import ProviderUnavailable
from logos_engine.testing import TranscriptLLM
from logos_engine.testing.replay import TranscriptMismatch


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


# -- the exact resume (design table: P1, P1b, P1c) ---------------------------------------------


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


def test_a_record_with_a_unicode_line_separator_is_one_line(tmp_path):
    store = DirectoryLogStore(tmp_path)
    records = [{"op": "a"}, {"op": "b", "text": "one two three"}, {"op": "c"}]
    for record in records:
        store.append("k", record)
    assert store.read("k") == records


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


async def test_resume_never_always_starts_over():
    logs = MemoryLogStore()
    script = [*searches(2), accept()]
    await go(Host(ScriptLLM(script), logs))
    again = ScriptLLM(script)
    result = await go(Host(again, logs), resume="never")
    assert result.stopped == "finished" and result.metrics["replayed"] is False
    assert again.calls == 3 and ops(logs).count("invoke_agent") == 2

    suspended = MemoryLogStore()
    host = Host(ScriptLLM(script), suspended, pause_on=at_turn(2))
    with pytest.raises(RunInterrupted):
        await go(host)
    host.llm = restart = ScriptLLM(script)
    await go(host, resume="never")
    assert restart.calls == 3  # a suspended run is not continued either


async def test_resume_finished_replays_an_accepted_answer_but_does_not_continue_a_suspended_run():
    script = [*searches(2), accept()]
    done = MemoryLogStore()
    await go(Host(ScriptLLM(script), done))
    none = ScriptLLM([])
    replay = await go(Host(none, done), resume="finished")
    assert replay.metrics["replayed"] is True and none.calls == 0

    suspended = MemoryLogStore()
    host = Host(ScriptLLM(script), suspended, pause_on=at_turn(2))
    with pytest.raises(RunInterrupted):
        await go(host)
    host.llm = restart = ScriptLLM(script)
    result = await go(host, resume="finished")
    assert result.metrics["resumed"] is False and restart.calls == 3
    assert ops(suspended).count("invoke_agent") == 2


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


async def test_observed_values_are_restored_so_the_validator_sees_them_after_a_fold():
    ran: list[str] = []

    def look(ctx, args: Q):
        ran.append(args.q)
        observe("papers", [args.q])
        return {"seen": args.q}

    tools = [Tool("look", "look", Q, look)]
    finish = Finish(
        Out, lambda out, trace: [] if out.answer in trace.seen("papers") else ["unseen"]
    )
    script = [step(("look", {"q": "p1"})), accept("p1")]
    logs = MemoryLogStore()
    host = Host(ScriptLLM(script), logs, pause_on=at_turn(1))
    with pytest.raises(RunInterrupted):
        await go(host, tools=tools, finish=finish)

    host.llm = ScriptLLM(script[1:])
    result = await go(host, tools=tools, finish=finish)
    assert result.stopped == "finished" and result.trace.seen("papers") == {"p1"}
    assert ran == ["p1"]  # the fold restored the observation; the tool did not run again

    none = ScriptLLM([])
    host.llm = none
    replay = await go(host, tools=tools, finish=finish)
    assert replay.metrics["replayed"] is True and none.calls == 0


async def test_restore_gets_each_calls_observed_values_in_order_before_any_tool_runs():
    def look(ctx, args: Q):
        observe("seen", [args.q, args.q + "!"])
        return {"seen": args.q}

    tools = [Tool("look", "look", Q, look)]
    script = [step(("look", {"q": "b"})), step(("look", {"q": "a"})), accept()]
    logs = MemoryLogStore()
    host = Host(ScriptLLM(script), logs, pause_on=at_turn(2))
    restored: list[list[dict]] = []
    restore = lambda trace: restored.append([c.observed for c in trace.calls])  # noqa: E731
    with pytest.raises(RunInterrupted):
        await go(host, tools=tools, restore=restore)
    assert restored == []  # a fresh run has nothing to restore

    host.llm = ScriptLLM(script[2:])
    result = await go(host, tools=tools, restore=restore)
    assert result.stopped == "finished"
    assert restored == [[{"seen": ["b", "b!"]}, {"seen": ["a", "a!"]}]]


async def test_a_run_that_stopped_at_a_limit_ends_the_same_way_without_a_call():
    logs = MemoryLogStore()
    first = await go(Host(ScriptLLM(searches(2)), logs), limits=AgentLimits(max_turns=2))
    assert first.stopped == "turns"

    none = ScriptLLM([])
    again = await go(Host(none, logs), limits=AgentLimits(max_turns=2))
    assert (again.stopped, again.reason) == ("turns", first.reason)
    assert none.calls == 0 and again.metrics["replayed"] is True
    assert len(again.trace.calls) == 2


async def test_a_stopped_run_given_a_higher_limit_continues_where_it_stopped():
    logs = MemoryLogStore()
    script = [*searches(2), accept()]
    first = await go(Host(ScriptLLM(script), logs), limits=AgentLimits(max_turns=2))
    assert first.stopped == "turns"

    rest = ScriptLLM(script[2:])
    more = await go(Host(rest, logs), limits=AgentLimits(max_turns=4))
    assert more.stopped == "finished" and rest.calls == 1  # turns 1-2 were not asked again
    assert more.metrics["resumed"] is True and len(more.trace.calls) == 3
    none = ScriptLLM([])
    again = await go(Host(none, logs), limits=AgentLimits(max_turns=4))
    assert again.metrics["replayed"] is True and none.calls == 0


class Retrying(ScriptLLM):
    """A client with its own retry limit: each reply took ``tries`` provider attempts."""

    max_attempts = 3

    def __init__(self, script, tries):
        super().__init__(script)
        self.tries = tries

    def complete(self, messages, tools, *, max_attempts=None, **kwargs):
        reply = super().complete(messages, tools, max_attempts=max_attempts, **kwargs)
        attempt = {"status": "success", "tokens": 30, "usage_bound": None}
        attempt |= {"tokens_in": 20, "tokens_out": 10, "tokens_cached": 0}
        return dataclasses.replace(reply, attempts=(attempt,) * self.tries)


async def test_max_attempts_counts_provider_retries_across_a_resume():
    limits = AgentLimits(max_attempts=5)
    logs = MemoryLogStore()
    llm = Retrying(searches(4), tries=2)
    host = Host(llm, logs, pause_on=at_turn(2))
    with pytest.raises(RunInterrupted):
        await go(host, limits=limits)  # two replies, two attempts each: 4 of 5
    assert [k["max_attempts"] for k in llm.kwargs] == [3, 3]  # the client's own limit is lower

    rest = Retrying(searches(4, start=2), tries=1)
    host.llm = rest
    result = await go(host, limits=limits)
    assert rest.kwargs[0]["max_attempts"] == 1  # only one attempt left
    assert result.stopped == "turns" and "5 provider attempts" in result.reason
    assert rest.calls == 1


async def test_a_run_that_failed_its_model_call_starts_over():
    logs = MemoryLogStore()
    failed = await go(Host(ScriptLLM([RuntimeError("bad gateway")]), logs))
    assert failed.stopped == "error"
    llm = ScriptLLM([accept()])
    assert (await go(Host(llm, logs))).stopped == "finished" and llm.calls == 1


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


async def test_an_observer_that_raises_after_a_reply_loses_no_model_call():
    class Raising(AgentObserver):
        def after_reply(self, turn, reply, llm):
            if turn == 1:
                raise RunInterrupted("paused")

    logs = MemoryLogStore()
    script = [*searches(1), accept()]
    with pytest.raises(RunInterrupted):
        await go(Host(ScriptLLM(script), logs), observer=Raising())
    rest = ScriptLLM(script[1:])
    result = await go(Host(rest, logs), observer=Raising())
    assert result.stopped == "finished" and rest.calls == 1  # turn 1 was not asked again


# -- stop rules ---------------------------------------------------------------------------------


async def test_the_same_rejection_three_times_in_a_row_stops_with_no_progress():
    finish = Finish(Out, lambda out, trace: ["the answer is too short"])
    llm = ScriptLLM([accept("a"), accept("b"), accept("c"), accept("d")])
    result = await go(Host(llm, MemoryLogStore()), finish=finish)
    assert result.stopped == "no_progress" and llm.calls == 3
    assert "3 times" in result.reason and "the answer is too short" in result.reason
    assert result.problems == ["the answer is too short"] and result.output is None


async def test_different_rejection_problems_do_not_trigger_no_progress():
    finish = Finish(Out, lambda out, trace: [f"bad {out.answer}"])
    llm = ScriptLLM([accept("a"), accept("a"), accept("b"), accept("b")])
    result = await go(Host(llm, MemoryLogStore()), finish=finish, limits=AgentLimits(max_turns=4))
    assert result.stopped == "turns" and llm.calls == 4  # never three alike in a row


async def test_three_turns_of_only_repeated_calls_stop_with_no_progress():
    ran: list[str] = []
    same = step(("search", {"q": "x"}))
    llm = ScriptLLM([same, same, same, same, accept()])
    result = await go(Host(llm, MemoryLogStore()), tools=[searcher(ran)])
    assert result.stopped == "no_progress" and llm.calls == 4 and ran == ["x"]
    assert result.metrics["memo_hits"] == 3 and "repeated" in result.reason


async def test_a_new_call_breaks_the_streak_of_repeated_calls():
    same = step(("search", {"q": "x"}))
    llm = ScriptLLM([same, same, same, step(("search", {"q": "y"})), same, same, accept()])
    result = await go(Host(llm, MemoryLogStore()))
    assert result.stopped == "finished" and result.metrics["memo_hits"] == 4


async def test_max_rejections_still_stops_with_rejected():
    finish = Finish(Out, lambda out, trace: [f"bad {out.answer}"])
    llm = ScriptLLM([accept("a"), accept("b"), accept("c")])
    result = await go(Host(llm, MemoryLogStore()), finish=finish, max_rejections=2)
    assert result.stopped == "rejected" and llm.calls == 2
    assert result.reason.startswith("rejected 2 times") and result.problems == ["bad b"]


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


async def test_a_resumed_run_that_spent_its_cap_makes_no_model_call():
    limits = AgentLimits(max_tokens=60)
    script = searches(3)
    logs = MemoryLogStore()
    host = Host(ScriptLLM(script), logs, pause_on=at_turn(2))
    with pytest.raises(RunInterrupted):
        await go(host, limits=limits)  # two calls: 60 tokens, the whole cap

    rest = ScriptLLM(script[2:])
    host.llm = rest
    result = await go(host, limits=limits)
    assert result.stopped == "tokens" and rest.calls == 0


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


# -- the model's view of a request --------------------------------------------------------------


async def test_a_prompt_projection_uses_the_last_reported_prompt_plus_the_new_messages(monkeypatch):
    def size(messages):
        return len(json.dumps(messages, default=str, ensure_ascii=False))

    seen: list[tuple[int, int]] = []  # (the projection, the size of the messages it saw)
    real = rules.needs_final_turn

    def spy(**kwargs):
        seen.append((kwargs["prompt"], size(kwargs["messages"])))
        return real(**kwargs)

    monkeypatch.setattr(rules, "needs_final_turn", spy)
    logs = MemoryLogStore()
    llm = ScriptLLM([step(("search", {"q": "x"}), usage=Usage(5000, 10)), accept()])
    await go(Host(llm, logs))

    (first, first_chars), (second, second_chars) = seen
    assert first == first_chars // 4  # no report yet: the estimate
    chats = [r for r in logs.read("a") if r["op"] == "chat"]
    assert chats[0]["prompt_chars"] == first_chars
    assert second == 5000 + (second_chars - first_chars) // 4  # the real size plus what was added
    assert [r["projected_prompt"] for r in chats] == [first, second]


async def test_a_reply_cut_at_the_output_limit_tells_the_model_so():
    cut = Reply(
        tool_calls=(ToolCall("c1", "finish", '{"answer": "a long ans'),),
        usage=USAGE,
        finish_reason="length",
    )
    llm = ScriptLLM([cut, accept()])
    result = await go(Host(llm, MemoryLogStore()))
    told = [m for m in llm.sent[1] if m["role"] == "tool"][-1]["content"]
    assert result.stopped == "finished" and "cut at the output limit" in told
    assert result.metrics["truncated_replies"] == 1

    # broken arguments of a reply that was not cut get the parse error, not the limit message
    broken = Reply(tool_calls=(ToolCall("c1", "finish", '{"answer": '),), usage=USAGE)
    llm = ScriptLLM([broken, accept()])
    await go(Host(llm, MemoryLogStore()))
    told = [m for m in llm.sent[1] if m["role"] == "tool"][-1]["content"]
    assert "output limit" not in told


async def test_a_transcript_replays_a_logged_run_and_a_changed_prompt_fails_at_turn_1():
    logs = MemoryLogStore()
    original = await go(Host(ScriptLLM([*searches(2), accept()]), logs))
    records = logs.read("a")

    replayed = await go(Host(TranscriptLLM(records, strict=True), MemoryLogStore()))
    assert replayed.stopped == "finished" and replayed.output == original.output

    with pytest.raises(TranscriptMismatch, match="turn 1"):
        await go(Host(TranscriptLLM(records, strict=True), MemoryLogStore()), system="changed")
    # a loose transcript only replays the replies
    loose = await go(Host(TranscriptLLM(records, strict=False), MemoryLogStore()), system="changed")
    assert loose.stopped == "finished"


# -- hosts --------------------------------------------------------------------------------------


def test_run_agent_blocking_works_with_a_standalone_host_outside_an_event_loop():
    budget = TokenBudget(10**6, name="pi")
    logs = MemoryLogStore()
    llm = ScriptLLM([*searches(1), accept()])
    host = StandaloneHost(llm, budget=budget, usage=UsageMeter(budget=budget), logs=logs)
    arguments = {
        "role": "stage",
        "system": "s",
        "task": "t",
        "tools": [searcher()],
        "finish": accepting(),
        "key": "a",
    }
    result = run_agent_blocking(host, "a", **arguments)
    assert result.stopped == "finished" and result.output.answer == "ok" and llm.calls == 2
    # A rerun is a new host over the same logs; the logged answer is returned.
    rerun = StandaloneHost(llm, budget=budget, usage=UsageMeter(budget=budget), logs=logs)
    again = run_agent_blocking(rerun, "a", **arguments)
    assert again.metrics["replayed"] is True and llm.calls == 2
    # The same call again on the same host is a second call: it runs.
    llm.script.extend([*searches(1), accept()])
    second = run_agent_blocking(rerun, "a", **arguments)
    assert second.metrics["replayed"] is False and llm.calls == 4


async def test_an_emit_without_check_records_the_activity_of_a_paused_run(tmp_path):
    from logos_contract import Phase

    from logos_engine import EngineSpec, Step
    from logos_engine.testing import EngineHarness

    outcome: dict[str, bool] = {}

    def s0(ctx):
        ctx._control.request_pause()
        ctx.emit("pp.noted", {"n": 1}, check=False)  # recorded: the agent loop checks later
        try:
            ctx.emit("pp.lost", {"n": 2})  # the default emit checks first
        except RunInterrupted:
            outcome["raised"] = True
            raise

    spec = EngineSpec(
        engine_key="pp",
        version="1",
        steps=[Step("s0", "S0", Phase.drafting, s0)],
        primary_artifact="out.md",
        output_schemas={"out.md": "pp.out/v1"},
        activity_types=["pp.noted", "pp.lost"],
    )
    async with EngineHarness(spec, tmp_path / "runs") as h:
        run_id = await h.create("auto")
        await h.wait_phase(run_id, "paused")
        await h.wait_delivered(run_id)
        assert [e.payload for e in h.platform.of_type("pp.noted")] == [{"n": 1}]
        assert h.platform.of_type("pp.lost") == [] and outcome == {"raised": True}
