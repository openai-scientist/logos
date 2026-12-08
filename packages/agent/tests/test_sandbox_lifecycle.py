"""A turn's sandbox lives as long as the turn: a turn that stops twice to wait for the
researcher, and goes on each time on another ``Runtime`` from its saved state, starts its
sandbox once and stops it once, when the turn ends. Scripted model, scripted sandbox session,
a fake SDK client that counts what it makes."""

from __future__ import annotations

import json

from agents.sandbox import SandboxRunConfig
from agents.sandbox.types import ExecResult
from agents.testing import ScriptedModel, assistant_message, function_call
from agents.testing.sandbox import scripted_sandbox_session

from logos_agent import (
    CellDisclosure,
    ExecDisclosure,
    MemoryRecord,
    MemorySeal,
    Result,
    Runtime,
    Sandbox,
    shell,
    shell_guardrail,
    tool,
)
from logos_agent.runtime import LiveSandboxes


@tool(reads_outcome=False, changes_data=True, decision=True, title="Đổi {column}")
def change(column: str) -> Result:
    """Change a column (the researcher approves)."""
    return Result({"changed": {"n": 1}})


def _exec(printed: str) -> dict:
    out = f"Chunk ID: a\nWall time: 0.1 seconds\nProcess exited with code 0\nOutput:\n{printed}"
    return {"method": "exec", "result": ExecResult(stdout=out.encode(), stderr=b"", exit_code=0)}


class Client:
    """An SDK client that makes scripted sessions and counts them."""

    def __init__(self) -> None:
        self.created: list = []
        self.deleted: list = []
        self.starts = 0

    async def create(self, *, snapshot=None, manifest=None, options=None):
        session = scripted_sandbox_session([_exec('{"x": {"n": 300}}')], manifest=manifest)
        start = session.start

        async def counted_start() -> None:
            self.starts += 1
            await start()

        session.start = counted_start
        self.created.append(session)
        return session

    async def delete(self, session):
        self.deleted.append(session)
        return session


def _runtime(model, client: Client, live: LiveSandboxes) -> Runtime:
    policy = ExecDisclosure(min_cell=5)
    guard = shell_guardrail(policy, lambda run: "run-1", lambda: {"x"})
    sandbox = Sandbox(
        run_config=SandboxRunConfig(client=client, options=object()),
        capabilities=[shell(guard, description=policy.policy())],
    )
    return Runtime(
        model=model,
        tools=[change],
        instructions="You are a research assistant.",
        record=MemoryRecord(),
        seal=MemorySeal(True),
        disclosure=CellDisclosure(),
        sandbox=sandbox,
        sandboxes=live,
    )


def _call(name: str, args: dict, call_id: str) -> dict:
    return {"output": [function_call(name, {**args, "why": "Needed."}, call_id=call_id)]}


async def _collect(stream) -> list[dict]:
    return [e async for e in stream]


async def test_a_turn_that_waits_twice_starts_its_sandbox_once():
    model = ScriptedModel(
        [
            _call("exec_command", {"cmd": "python3 a.py"}, "x1"),
            _call("change", {"column": "a"}, "c1"),
            _call("change", {"column": "b"}, "c2"),
            {"output": [assistant_message("done")]},
        ]
    )
    client, live = Client(), LiveSandboxes()
    first = _runtime(model, client, live)
    events = await _collect(first.stream("change a and b"))
    assert events[-1]["status"] == "waiting_approval"
    turn_id = json.loads(first.outcome.state)["turn_id"]
    assert list(live.held) == [turn_id] and client.deleted == []

    second = _runtime(model, client, live)  # the next request: another runtime, same turn
    events = await _collect(second.resume_stream(first.outcome.state, approve=["c1"]))
    assert events[-1]["status"] == "waiting_approval"
    assert client.deleted == []

    third = _runtime(model, client, live)
    events = await _collect(third.resume_stream(second.outcome.state, approve=["c2"]))
    assert events[-1]["status"] == "done"

    assert len(client.created) == 1 and live.started == 1 and client.starts == 1
    assert client.deleted == client.created  # stopped once, when the turn ended
    assert live.held == {}


async def test_a_turn_that_ends_after_a_rejection_stops_its_sandbox():
    model = ScriptedModel(
        [_call("change", {"column": "a"}, "c1"), {"output": [assistant_message("not changed")]}]
    )
    client, live = Client(), LiveSandboxes()
    rt = _runtime(model, client, live)
    events = await _collect(rt.stream("change a"))
    assert events[-1]["status"] == "waiting_approval"
    again = _runtime(model, client, live)
    events = await _collect(again.resume_stream(rt.outcome.state, reject=["c1"]))
    assert events[-1]["status"] != "waiting_approval"
    assert client.deleted == client.created and live.held == {}


async def test_a_turn_left_waiting_past_the_hold_gives_its_sandbox_back_and_goes_on_in_a_new_one():
    model = ScriptedModel(
        [
            _call("exec_command", {"cmd": "python3 a.py"}, "x1"),
            _call("change", {"column": "a"}, "c1"),
            _call("exec_command", {"cmd": "python3 b.py"}, "x2"),
            {"output": [assistant_message("done")]},
        ]
    )
    client, live = Client(), LiveSandboxes(hold_seconds=0)
    first = _runtime(model, client, live)
    events = await _collect(first.stream("run, then change a"))
    assert events[-1]["status"] == "waiting_approval" and list(live.waiting)
    # any later sandbox work sweeps the turns that waited past the hold: the container goes
    assert await live.sweep() and live.held == {} and client.deleted == client.created
    again = _runtime(model, client, live)
    events = await _collect(again.resume_stream(first.outcome.state, approve=["c1"]))
    assert events[-1]["status"] == "done"
    assert len(client.created) == 2 and client.deleted == client.created and live.held == {}
