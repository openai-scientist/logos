"""Cancelling a turn before the run of the model has begun."""

from __future__ import annotations

import asyncio

from agents.testing import ScriptedModel, assistant_message, function_call

from logos_agent import CellDisclosure, MemoryRecord, MemorySeal, Mode, Runtime, tool


class HeldRecord(MemoryRecord):
    """A record whose write of ``turn.started`` waits until it is released."""

    def __init__(self) -> None:
        super().__init__()
        self.entered = asyncio.Event()
        self.release = asyncio.Event()

    async def append(self, obj) -> None:
        if obj["type"] == "turn.started":
            self.entered.set()
            await self.release.wait()
        super().append(obj)


async def test_a_turn_cancelled_before_the_model_runs_calls_no_model_and_no_tool():
    ran: list[str] = []

    @tool(reads_outcome=False, changes_data=False, decision=False)
    def count_rows(group: str) -> dict:
        """Count the rows of a group."""
        ran.append(group)
        return {"n": 5}

    model = ScriptedModel(
        [[function_call("count_rows", {"group": "a"}, call_id="c1")], [assistant_message("never")]]
    )
    record = HeldRecord()
    rt = Runtime(
        model=model,
        tools=[count_rows],
        instructions="You are a research assistant.",
        record=record,
        seal=MemorySeal(True),
        disclosure=CellDisclosure(),
        mode=Mode.TOGETHER,
    )
    events: list[dict] = []

    async def consume():
        async for event in rt.stream("count"):
            events.append(event)

    consumer = asyncio.create_task(consume())
    await asyncio.wait_for(record.entered.wait(), 5)
    await rt.cancel()  # the turn has begun; the model's run has not
    record.release.set()
    await asyncio.wait_for(consumer, 5)

    assert model.remaining_steps == 2  # the model was never called
    assert ran == []
    assert [e["type"] for e in events] == ["turn.started", "usage", "turn.finished"]
    assert events[1]["calls_started"] == 0
    assert events[-1]["status"] == "cancelled"
    assert record.entries == events
    assert (rt.outcome.status, rt.outcome.state) == ("cancelled", None)
