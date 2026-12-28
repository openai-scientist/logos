"""What the agent does and why: the reason of each call, the model's thoughts, the runs of the
sandbox held back and retried, and a turn that reaches its limit of model calls. Scripted model
and scripted sandbox."""

from __future__ import annotations

import hashlib
import json

import pytest
from agents.sandbox import SandboxRunConfig
from agents.sandbox.types import ExecResult
from agents.testing import ScriptedModel, assistant_message, function_call
from agents.testing.sandbox import scripted_sandbox_session
from agents.usage import Usage
from openai.types.responses import ResponseReasoningItem
from openai.types.responses.response_reasoning_item import Content, Summary
from openai.types.responses.response_usage import OutputTokensDetails

from logos_agent import (
    CellDisclosure,
    ExecDisclosure,
    MemoryRecord,
    Refused,
    Result,
    Runtime,
    Sandbox,
    shell,
    shell_guardrail,
    tool,
)
from logos_agent.runtime import TOGETHER

RAW_VALUE = "Le Thi Raw 1987-03-04"
received: list[dict] = []


@tool(reads_outcome=False, changes_data=False, decision=False, title="Count the rows of {group}")
def count_rows(group: str) -> Result:
    """Count the rows of a group."""
    received.append({"group": group})
    return Result({"count": {"n": 50}})


def usage(i: int, o: int, reasoning: int = 0) -> Usage:
    return Usage(
        requests=1,
        input_tokens=i,
        output_tokens=o,
        total_tokens=i + o,
        output_tokens_details=OutputTokensDetails(reasoning_tokens=reasoning),
    )


def make(model, tools=(count_rows,), **kw) -> Runtime:
    return Runtime(
        model=model,
        tools=list(tools),
        instructions="You are a research assistant.",
        record=kw.pop("record", MemoryRecord()),
        disclosure=CellDisclosure(min_cell=5),
        **kw,
    )


def thought(text: str) -> ResponseReasoningItem:
    return ResponseReasoningItem(
        id="r1",
        type="reasoning",
        summary=[Summary(text=text, type="summary_text")],
        content=[Content(text=text, type="reasoning_text")],
    )


async def collect(stream) -> list[dict]:
    return [e async for e in stream]


def of(events, kind):
    return [e for e in events if e["type"] == kind]


async def test_every_tool_requires_why_the_function_never_gets_it_and_the_start_shows_it():
    received.clear()
    model = ScriptedModel(
        [
            {"output": [function_call(
                "count_rows", {"group": "a", "why": "To size group a."}, call_id="c1")]},
            {"output": [assistant_message("50 rows.")]},
        ]
    )  # fmt: skip
    rt = make(model)
    for t in rt.agent.tools:
        if t.name == TOGETHER:  # each call it makes says why
            continue
        assert t.params_json_schema["properties"]["why"]["type"] == "string", t.name
        assert "why" in t.params_json_schema["required"], t.name
    events = await collect(rt.stream("how many?"))
    assert received == [{"group": "a"}]
    (started,) = of(events, "tool.started")
    assert started["why"] == "To size group a."
    assert started["title"] == "Count the rows of a"
    assert started["arguments"] == {"group": "a"}


async def test_a_call_the_researcher_approves_is_asked_a_reason_they_can_read():
    @tool(reads_outcome=False, changes_data=False, decision=True, title="Choose {name}")
    async def choose(name: str) -> str:
        """Choose."""
        return name

    rt = make(ScriptedModel([]), tools=[count_rows, choose])
    offered = {
        t.name: t.params_json_schema["properties"]["why"].get("description")
        for t in rt.agent.tools
        if t.name != TOGETHER
    }
    assert "what is lost if they say no" in offered["choose"]
    # what any other call says is told once, not in each tool
    assert offered["count_rows"] is None and "at most 12 words" in rt.instructions


async def test_a_thought_becomes_an_event_with_its_words_and_tokens():
    model = ScriptedModel(
        [
            {"output": [thought("I should count the rows first."), assistant_message("ok")],
             "usage": usage(10, 30, reasoning=21)},
        ]
    )  # fmt: skip
    record = MemoryRecord()
    events = await collect(make(model, record=record).stream("go"))
    (event,) = of(events, "agent.reasoning")
    assert event["text"] == "I should count the rows first.\nI should count the rows first."
    assert (event["tokens"], event["withheld"]) == (21, False)
    assert event in record.entries


async def test_a_thought_holding_a_value_of_a_row_is_withheld_and_keeps_only_its_tokens():
    model = ScriptedModel(
        [
            {"output": [thought(f"The first row is {RAW_VALUE}."), assistant_message("ok")],
             "usage": usage(10, 30, reasoning=12)},
        ]
    )  # fmt: skip
    record = MemoryRecord()
    events = await collect(make(model, record=record).stream("go"))
    (event,) = of(events, "agent.reasoning")
    assert event["withheld"] is True and event["tokens"] == 12 and "text" not in event
    assert "1987-03" not in json.dumps(record.entries)


def _exec(printed: str) -> dict:
    out = f"Chunk ID: a\nWall time: 0.1 seconds\nProcess exited with code 0\nOutput:\n{printed}"
    return {"method": "exec", "result": ExecResult(stdout=out.encode(), stderr=b"", exit_code=0)}


async def test_the_turns_usage_counts_held_back_runs_retries_and_what_the_retries_cost():
    policy = ExecDisclosure(min_cell=5)
    runs = []
    guard = shell_guardrail(policy, lambda run: runs.append(run) or f"run-{len(runs)}",
                            lambda: {"age"})  # fmt: skip
    session = scripted_sandbox_session(
        [_exec('{"head": [[1, 2]]}'), _exec('{"age": {"n": 300, "mean": 41.0}}')]
    )
    sandbox = Sandbox(
        run_config=SandboxRunConfig(session=session),
        capabilities=[shell(guard, description=policy.policy())],
    )
    model = ScriptedModel(
        [
            {"output": [function_call("exec_command", {"cmd": "python3 a.py", "why": "Look."},
                                      call_id="x1")], "usage": usage(100, 10)},
            {"output": [function_call("exec_command", {"cmd": "python3 b.py", "why": "Again."},
                                      call_id="x2")], "usage": usage(200, 20)},
            {"output": [assistant_message("mean 41")], "usage": usage(300, 5)},
        ]
    )  # fmt: skip
    rt = make(model, sandbox=sandbox, price=lambda i, o: (i + o) / 1000)
    events = await collect(rt.stream("age?"))
    finished = of(events, "tool.finished")
    assert [(e["execution_status"], e["output_status"]) for e in finished] == [
        ("succeeded", "withheld"),
        ("succeeded", "shown"),
    ]
    assert finished[0]["status"] == "withheld"
    (started, _) = of(events, "tool.started")
    assert (started["why"], started["title"]) == ("Look.", "Run code in the sandbox")
    (used,) = of(events, "usage")
    retries = used["retries"]
    assert (retries["withheld_runs"], retries["retries"]) == (1, 1)
    assert (retries["input_tokens"], retries["output_tokens"]) == (200, 20)
    assert retries["cost_usd"] == pytest.approx(0.22)
    assert retries["duration_ms"] >= 0
    # the sandbox's tool, as the model is offered it: ``why`` required, the policy described
    (shell_tool,) = [t for t in model.calls[0].tools if t.name == "exec_command"]
    assert "why" in shell_tool.params_json_schema["required"]
    assert shell_tool.description == policy.policy()


async def test_a_turn_that_hits_the_safety_net_ends_incomplete_with_a_summary():
    calls = [
        {"output": [function_call("count_rows", {"group": g, "why": "Count."}, call_id=f"c{g}")]}
        for g in ("a", "b")
    ]
    rt = make(ScriptedModel(calls))
    events = await collect(rt.stream("count everything", max_turns=2))
    assert events[-1]["status"] == "incomplete"
    assert rt.outcome.status == "incomplete"
    (done,) = of(events, "message.done")
    assert "safety net of 2 model calls" in done["text"]
    assert "Count the rows of a" in done["text"] and "continue" in done["text"]


def _count(group: str, why: str = "Count.", call_id: str = "c1") -> dict:
    return {"output": [function_call("count_rows", {"group": group, "why": why}, call_id=call_id)]}


async def test_a_spent_budget_pauses_the_turn_and_continue_runs_the_waiting_call_only():
    received.clear()
    spent = {"over": False}

    def budget():
        return spent["over"]

    model = ScriptedModel(
        [
            _count("a", call_id="c1"),
            _count("b", call_id="c2"),
            {"output": [assistant_message("both counted")]},
        ]
    )
    rt = make(model, budget=budget)
    stream = rt.stream("count a and b")
    events = []
    async for event in stream:
        events.append(event)
        if event["type"] == "tool.finished":
            spent["over"] = True  # the first call used up the budget
    assert events[-1]["status"] == "paused" and rt.outcome.status == "paused"
    (asked,) = of(events, "approval.requested")
    assert asked["reason"] == "budget" and asked["done"] == ["Count the rows of a"]
    assert asked["next"] == "Count the rows of b"
    assert received == [{"group": "a"}]
    spent["over"] = False  # the budget was raised
    again = make(model, budget=budget)
    resumed = await collect(again.resume_stream(rt.outcome.state, approve=["c2"]))
    assert resumed[-1]["status"] == "done"
    assert received == [{"group": "a"}, {"group": "b"}]  # a did not run again
    assert "Count the rows of a" not in json.dumps(of(resumed, "tool.started"))


async def test_a_decision_is_asked_with_its_card_even_when_the_budget_is_spent():
    """A yes to go on spending was kept as a yes to a change the person was not shown."""

    def shown(group: str) -> Result:
        return Result({"dropped": group}, words=("dropped",))

    @tool(reads_outcome=False, changes_data=False, decision=True, title="Drop", preview=shown)
    def drop_rows(group: str) -> Result:
        """Drop the rows of a group."""
        return Result({"dropped": group})

    model = ScriptedModel(
        [{"output": [function_call("drop_rows", {"group": "a", "why": "w"}, call_id="c1")]}]
    )
    events = await collect(make(model, (drop_rows,), budget=lambda: True).stream("drop a"))
    (asked,) = of(events, "approval.requested")
    assert asked["reason"] == "approval" and asked["preview"] == {"dropped": "a"}


async def test_a_refused_call_ends_there_though_the_reason_is_gone_a_moment_later():
    """It once skipped the card and ran: what refused it had ended, and nobody had approved."""
    reasons, ran = ["a review runs"], []

    @tool(reads_outcome=False, changes_data=False, decision=True, title="Publish",
          refuses=lambda _args: reasons.pop() if reasons else None)  # fmt: skip
    def publish(group: str) -> Result:
        """Publish a group."""
        ran.append(group)
        return Result({"published": group})

    call = function_call("publish", {"group": "a", "why": "w"}, call_id="c1")
    model = ScriptedModel([{"output": [call]}, {"output": [assistant_message("done")]}])
    events = await collect(make(model, (publish,)).stream("publish a"))
    assert not ran and not of(events, "approval.requested")
    assert "a review runs" in json.dumps(of(events, "tool.finished"))


async def test_the_same_call_twice_answers_with_the_first_result_and_runs_once():
    received.clear()
    model = ScriptedModel(
        [
            _count("a", call_id="c1"),
            _count("a", why="Again.", call_id="c2"),
            {"output": [assistant_message("done")]},
        ]
    )
    events = await collect(make(model).stream("count a twice"))
    assert received == [{"group": "a"}]
    first, second = of(events, "tool.finished")
    assert second.get("repeated") is True and first.get("repeated") is None
    # how long the call took, not where the machine's clock stands
    assert all(e["duration_ms"] < 60_000 for e in (first, second))
    sent = json.dumps(model.calls[2].input, default=str)
    assert "already ran" in sent


async def test_a_read_runs_again_once_a_write_came_between_the_two_calls():
    states = iter(["before", "after"])

    @tool(
        reads_outcome=False, changes_data=False, decision=False, words=["state", "before", "after"]
    )
    def look() -> Result:
        """Read the study."""
        return Result({"state": next(states)})

    @tool(reads_outcome=False, changes_data=False, decision=False)
    def revise() -> Result:
        """Revise the study."""
        return Result({})

    model = ScriptedModel([
        {"output": [function_call("look", {"why": "Look."}, call_id="l1")]},
        {"output": [function_call("revise", {"why": "Revise."}, call_id="r1")]},
        {"output": [function_call("look", {"why": "Look."}, call_id="l2")]},
        {"output": [assistant_message("done")]},
    ])  # fmt: skip
    events = await collect(make(model, tools=(look, revise)).stream("look, revise, look"))
    assert [e.get("repeated") for e in of(events, "tool.finished")] == [None, None, None]
    assert "after" in json.dumps(model.calls[3].input, default=str)


async def test_a_tool_that_shows_the_study_as_it_stands_runs_again_on_the_same_call():
    states = iter(["before", "after"])

    words = ["state", "before", "after"]

    @tool(reads_outcome=False, changes_data=False, decision=False, words=words, current=True)
    def preview() -> Result:
        """Preview the package."""
        return Result({"state": next(states)})

    call = [{"output": [function_call("preview", {"why": "Look."}, call_id=f"p{i}")]}
            for i in (1, 2)]  # fmt: skip
    model = ScriptedModel([*call, {"output": [assistant_message("done")]}])
    events = await collect(make(model, tools=(preview,)).stream("preview twice"))
    assert [e.get("repeated") for e in of(events, "tool.finished")] == [None, None]
    assert "after" in json.dumps(model.calls[2].input, default=str)


async def test_the_same_exec_call_twice_runs_twice():
    policy = ExecDisclosure(min_cell=5)
    runs = []
    guard = shell_guardrail(policy, lambda r: runs.append(r) or f"run-{len(runs)}", lambda: {"age"})
    session = scripted_sandbox_session([_exec('{"age": {"n": 300, "mean": 41.0}}')] * 2)
    sandbox = Sandbox(
        run_config=SandboxRunConfig(session=session),
        capabilities=[shell(guard, description=policy.policy())],
    )
    ask = {"cmd": "python3 a.py", "why": "Look."}
    model = ScriptedModel(
        [
            {"output": [function_call("exec_command", ask, call_id="x1")]},
            {"output": [function_call("exec_command", {**ask, "why": "Once more."},
                                      call_id="x2")]},
            {"output": [assistant_message("41")]},
        ]
    )  # fmt: skip
    await collect(make(model, sandbox=sandbox).stream("age?"))
    # an agent with a sandbox was told first, by the SDK, that it is a coding agent
    assert "coding agent" not in model.calls[0].system_instructions
    assert len(runs) == 2  # the files it reads may have changed since


async def test_a_file_run_again_after_another_command_runs_on_what_it_holds_now():
    policy = ExecDisclosure(min_cell=5)
    runs = []
    guard = shell_guardrail(policy, lambda r: runs.append(r) or f"run-{len(runs)}", lambda: {"age"})
    session = scripted_sandbox_session([
        _exec('{"age": {"n": 300, "mean": 41.0}}'),
        _exec('{"age": {"n": 300}}'),
        _exec('{"age": {"n": 300, "mean": 52.0}}'),
    ])  # fmt: skip
    sandbox = Sandbox(
        run_config=SandboxRunConfig(session=session),
        capabilities=[shell(guard, description=policy.policy())],
    )
    commands = ["python3 a.py", "sed -i s/mean/median/ a.py", "python3 a.py"]
    calls = [{"output": [function_call("exec_command", {"cmd": c, "why": "Look."}, call_id=c + i)]}
             for c, i in zip(commands, "abc", strict=True)]  # fmt: skip
    model = ScriptedModel([*calls, {"output": [assistant_message("52")]}])
    await collect(make(model, sandbox=sandbox).stream("age?"))
    assert len(runs) == 3
    assert "52.0" in json.dumps(model.calls[3].input, default=str)


def test_the_model_client_waits_out_an_outage_of_the_provider():
    """The SDK's own waits (at most 8 s) ended the turn on a minute's outage: the client waits
    ``RETRY_WAITS``, or longer when the provider asks for it."""
    import httpx
    from openai._models import FinalRequestOptions

    from logos_agent import AgentConfig, build_model
    from logos_agent.config import RETRY_WAITS

    client = build_model(AgentConfig(base_url="http://x.test/v1", model="m", api_key="k"))._client
    options = FinalRequestOptions(method="post", url="/chat/completions")
    waits = [
        client._calculate_retry_timeout(left, options, None)
        for left in range(client.max_retries, 0, -1)
    ]
    assert waits == list(RETRY_WAITS) and sum(waits) >= 120
    asked = httpx.Headers({"retry-after": "100"})
    assert client._calculate_retry_timeout(client.max_retries, options, asked) == 100
    assert client.with_options(max_retries=0).__class__ is client.__class__


slow_runs: list[str] = []


class TurnClock:
    """The clock of the runtime: it moves only when a test moves it."""

    def __init__(self) -> None:
        self.now = 1000.0

    def monotonic(self) -> float:
        return self.now


turn_clock = TurnClock()


@pytest.fixture
def moved_by_hand(monkeypatch):
    monkeypatch.setattr("logos_agent.runtime.time", turn_clock)


@tool(reads_outcome=False, changes_data=False, decision=False, title="Count slowly {group}")
async def count_slowly(group: str) -> Result:
    """Count the rows of a group, slowly."""
    slow_runs.append(group)
    turn_clock.now += 0.3
    return Result({"count": {"n": 50}})


def _slow(group: str, call_id: str) -> dict:
    call = function_call("count_slowly", {"group": group, "why": "Count."}, call_id=call_id)
    return {"output": [call]}


async def test_a_turn_is_measured_by_its_work_and_never_cut_or_told_of_time(moved_by_hand):
    slow_runs.clear()
    model = ScriptedModel(
        [_slow("a", "c1"), _slow("b", "c2"), {"output": [assistant_message("both counted")]}]
    )
    rt = make(model, tools=(count_slowly,))
    events = await collect(rt.stream("count a and b"))
    assert slow_runs == ["a", "b"] and rt.outcome.output == "both counted"
    first, *later = model.calls
    assert all(c.system_instructions == first.system_instructions for c in later)
    (used,) = of(events, "usage")
    assert used["timing"]["worked_ms"] == pytest.approx(600)


@tool(reads_outcome=False, changes_data=False, decision=True, title="Choose group {group}")
def choose_group(group: str) -> Result:
    """Choose the group the study is about."""
    return Result({"chosen": {"group": group}})


async def test_a_wait_for_the_researcher_does_not_count_as_the_turns_work(moved_by_hand):
    slow_runs.clear()
    choose = function_call("choose_group", {"group": "a", "why": "Choose."}, call_id="d1")
    steps = [_slow("a", "c1"), {"output": [choose]}, {"output": [assistant_message("chosen")]}]
    waiting = await make(ScriptedModel(steps), tools=(count_slowly, choose_group)).run("go")
    assert waiting.status == "waiting_approval"
    turn_clock.now += 500  # the researcher takes a while
    later = make(ScriptedModel(steps[2:]), tools=(count_slowly, choose_group))
    events = await collect(later.resume_stream(waiting.state, approve=["d1"]))
    assert later.outcome.status == "done"
    (used,) = of(events, "usage")
    # the slow count before the card is the turn's work; the wait for the researcher is not
    assert used["timing"]["worked_ms"] == pytest.approx(300)


async def test_a_command_that_failed_and_one_held_back_record_how_each_ended():
    """A stop by an error of the code and a stop by a rule are told apart on the record: the
    command's exit code, and the rule that held its output back."""
    policy = ExecDisclosure(min_cell=5)
    failed = "Chunk ID: a\nWall time: 0.1 seconds\nProcess exited with code 1\nOutput:\n" + (
        "Traceback (most recent call last):\nKeyError: 'agee'\n"
    )
    guard = shell_guardrail(policy, lambda run: "run-1", lambda: {"age"})
    session = scripted_sandbox_session(
        [
            {"method": "exec",
             "result": ExecResult(stdout=failed.encode(), stderr=b"", exit_code=1)},
            _exec('{"head": [[1, 2]]}'),
        ]
    )  # fmt: skip
    sandbox = Sandbox(
        run_config=SandboxRunConfig(session=session),
        capabilities=[shell(guard, description=policy.policy())],
    )
    model = ScriptedModel(
        [
            {"output": [function_call("exec_command", {"cmd": "python3 a.py", "why": "Look."},
                                      call_id="x1")]},
            {"output": [function_call("exec_command", {"cmd": "python3 b.py", "why": "Again."},
                                      call_id="x2")]},
            {"output": [assistant_message("done")]},
        ]
    )  # fmt: skip
    events = await collect(make(model, sandbox=sandbox).stream("age?"))
    error, held = of(events, "tool.finished")
    assert (error["status"], error["exit_code"]) == ("failed", 1)
    assert (held["status"], held["exit_code"]) == ("withheld", 0)
    assert error["reason_code"] == "exit_code" and held["reason_code"] not in (None, "exit_code")


async def test_a_run_records_its_stdout_and_stderr_apart_and_its_exit_code():
    """The SDK joins the two streams into one text for the model; the record keeps each apart, by
    its sha256 and size, never its text."""
    policy = ExecDisclosure(min_cell=5)
    guard = shell_guardrail(policy, lambda run: "run-1", lambda: {"age"})
    printed = (
        'Chunk ID: a\nWall time: 0.1 seconds\nProcess exited with code 0\nOutput:\n{"age": 1}\n'
    )
    warning = f"UserWarning: {RAW_VALUE}\n"
    session = scripted_sandbox_session(
        [{"method": "exec", "result": ExecResult(
            stdout=printed.encode(), stderr=warning.encode(), exit_code=0)}]
    )  # fmt: skip
    sandbox = Sandbox(
        run_config=SandboxRunConfig(session=session),
        capabilities=[shell(guard, description=policy.policy())],
    )
    model = ScriptedModel(
        [
            {"output": [function_call("exec_command", {"cmd": "python3 a.py", "why": "Look."},
                                      call_id="x1")]},
            {"output": [assistant_message("done")]},
        ]
    )  # fmt: skip
    record = MemoryRecord()
    events = await collect(make(model, sandbox=sandbox, record=record).stream("age?"))
    (finished,) = of(events, "tool.finished")
    assert finished["exit_code"] == 0
    assert finished["stdout"] == {
        "sha256": hashlib.sha256(printed.encode()).hexdigest(),
        "bytes": len(printed.encode()),
    }
    assert finished["stderr"] == {
        "sha256": hashlib.sha256(warning.encode()).hexdigest(),
        "bytes": len(warning.encode()),
    }
    assert "sent_text" in finished  # the combined answer the model got stays
    assert "1987-03" not in json.dumps(record.entries)


async def test_each_model_call_records_the_providers_ids_or_none():
    model = ScriptedModel(
        [
            {"output": [function_call("count_rows", {"group": "a", "why": "Count."},
                                      call_id="c1")],
             "response_id": "resp-1", "request_id": "req-1"},
            {"output": [assistant_message("ok")], "response_id": None, "request_id": None},
        ]
    )  # fmt: skip
    events = await collect(make(model).stream("go"))
    (used,) = of(events, "usage")
    first, last = used["calls"]
    assert (first["response_id"], first["request_id"], first["output_items"]) == (
        "resp-1",
        "req-1",
        1,
    )
    assert (last["response_id"], last["request_id"], last["output_items"]) == (None, None, 1)


async def test_a_tool_that_ends_the_turn_ends_it_without_another_model_call_once_it_ran():
    tries = []

    @tool(reads_outcome=False, changes_data=False, decision=False, ends_turn=True)
    def conclude(verdict: str) -> Result:
        """End with a verdict."""
        tries.append(verdict)
        if verdict == "bad":
            raise Refused("say a good verdict")
        return Result({"verdict": verdict})

    model = ScriptedModel(
        [
            {"output": [function_call("conclude", {"verdict": "bad", "why": "End."},
                                      call_id="c1")]},
            {"output": [function_call("conclude", {"verdict": "good", "why": "End."},
                                      call_id="c2")]},
        ]
    )  # fmt: skip
    rt = make(model, tools=(conclude,))
    events = await collect(rt.stream("go"))
    assert tries == ["bad", "good"]  # the refused call did not end the turn
    assert len(model.calls) == 2  # no third call only to close the turn
    assert rt.outcome.status == "done"
    (used,) = of(events, "usage")
    assert used["calls_started"] == 2
