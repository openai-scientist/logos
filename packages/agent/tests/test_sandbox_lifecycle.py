"""A turn's sandbox lives as long as the turn: a turn that stops twice to wait for the
researcher, and goes on each time on another ``Runtime`` from its saved state, starts its
sandbox once and stops it once, when the turn ends. Scripted model, scripted sandbox session,
a fake SDK client that counts what it makes."""

from __future__ import annotations

import pytest
from agents.sandbox import SandboxRunConfig
from agents.sandbox.errors import ExecTransportError
from agents.sandbox.types import ExecResult
from agents.testing import ScriptedModel, assistant_message, function_call
from agents.testing.sandbox import scripted_sandbox_session

from logos_agent import (
    CellDisclosure,
    ExecDisclosure,
    MemoryRecord,
    Result,
    Runtime,
    Sandbox,
    shell,
    shell_guardrail,
    tool,
)
from logos_agent.runtime import LiveSandboxes


@tool(reads_outcome=False, changes_data=True, decision=True, title="Change {column}")
def change(column: str) -> Result:
    """Change a column (the researcher approves)."""
    return Result({"changed": {"n": 1}})


def _exec(printed: str) -> dict:
    out = f"Chunk ID: a\nWall time: 0.1 seconds\nProcess exited with code 0\nOutput:\n{printed}"
    return {"method": "exec", "result": ExecResult(stdout=out.encode(), stderr=b"", exit_code=0)}


class Client:
    """An SDK client that makes scripted sessions and counts them."""

    def __init__(self, lost: int = 0, step: dict | None = None) -> None:
        self.step = step or _exec('{"x": {"n": 300}}')  # what a session does with its command
        self.created: list = []
        self.deleted: list = []
        self.starts = 0
        self.lost = lost  # how many starts lose Docker's exec reply while the files go in

    async def create(self, *, snapshot=None, manifest=None, options=None):
        session = scripted_sandbox_session([self.step], manifest=manifest)
        start = session.start

        async def counted_start() -> None:
            self.starts += 1
            if self.starts <= self.lost:
                raise ExecTransportError(command=["mkdir", "-p", "/workspace"])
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
        disclosure=CellDisclosure(min_cell=5),
        sandbox=sandbox,
        sandboxes=live,
    )


def _call(name: str, args: dict, call_id: str) -> dict:
    return {"output": [function_call(name, {**args, "why": "Needed."}, call_id=call_id)]}


async def _collect(stream) -> list[dict]:
    return [e async for e in stream]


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
    assert events[-1]["status"] == "done"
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


async def test_a_command_whose_reply_is_lost_is_not_run_again():
    """The reply of the command itself was lost: it may have run, so the turn never runs it a
    second time by itself. The turn ends failed on the record, with the loss as its cause."""
    model = ScriptedModel(
        [
            _call("exec_command", {"cmd": "python3 a.py"}, "x1"),
            {"output": [assistant_message("the run was lost")]},
        ]
    )
    lost = {"method": "exec", "error": ExecTransportError(command=["python3", "a.py"])}
    client, live = Client(step=lost), LiveSandboxes()
    events: list[dict] = []
    with pytest.raises(ExecTransportError):
        async for event in _runtime(model, client, live).stream("run a"):
            events.append(event)
    assert client.starts == 1 and len(client.created) == 1
    assert events[-1]["type"] == "turn.finished" and events[-1]["status"] == "failed"
    assert events[-1]["error"] == "ExecTransportError"
    assert client.deleted == client.created and live.held == {}
