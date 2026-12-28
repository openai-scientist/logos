"""Cancelling a turn before the run of the model has begun."""

from __future__ import annotations

import asyncio

from agents.testing import ScriptedModel, assistant_message, function_call

from logos_agent import (
    CellDisclosure,
    MemoryRecord,
    Refused,
    Role,
    Runtime,
    cancelled_with_turn,
    tool,
)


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
        disclosure=CellDisclosure(min_cell=5),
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


async def test_a_cancel_before_the_turn_begins_holds():
    model = ScriptedModel([[assistant_message("never")], [assistant_message("next")]])
    rt = Runtime(
        model=model, tools=[], instructions="You are a research assistant.",
        record=MemoryRecord(), disclosure=CellDisclosure(min_cell=5),
    )  # fmt: skip
    await rt.cancel()
    assert (await rt.run("count")).status == "cancelled"
    assert model.remaining_steps == 2
    await rt.cancel()  # its turn is over: nothing to cancel, and the next one runs
    assert (await rt.run("again")).status == "done"


async def test_what_a_call_runs_under_the_turn_is_cancelled_with_it():
    held = HeldRecord()
    under = Runtime(
        model=(reader := ScriptedModel([[assistant_message("never")]])),
        tools=[],
        instructions="You read for the assistant.",
        record=held,
        disclosure=CellDisclosure(min_cell=5),
        role=Role.READER,
    )

    @tool(reads_outcome=False, changes_data=False, decision=False)
    async def read_apart() -> dict:
        """Run a reader and wait for it."""
        cancelled_with_turn(under)
        return {"status": (await under.run("read")).status}

    main = Runtime(
        model=ScriptedModel(
            [[function_call("read_apart", {}, call_id="c1")], [assistant_message("never")]]
        ),
        tools=[read_apart],
        instructions="You are a research assistant.",
        record=MemoryRecord(),
        disclosure=CellDisclosure(min_cell=5),
    )
    running = asyncio.create_task(main.run("go"))
    await asyncio.wait_for(held.entered.wait(), 5)
    cancelling = asyncio.create_task(main.cancel())
    await asyncio.sleep(0)
    held.release.set()
    await asyncio.wait_for(asyncio.gather(running, cancelling), 5)

    assert (under.outcome.status, main.outcome.status) == ("cancelled", "cancelled")
    assert reader.remaining_steps == 1


async def test_readers_are_cancelled_together_and_none_starts_after_the_cancel():
    held = [HeldRecord(), HeldRecord()]
    pressed, refused = asyncio.Event(), []
    late = ScriptedModel([[assistant_message("never")]])

    def reader(model, record):
        return Runtime(model=model, tools=[], instructions="You read.", record=record,
                       disclosure=CellDisclosure(min_cell=5), role=Role.READER)  # fmt: skip

    under = [reader(ScriptedModel([[assistant_message("never")]]), r) for r in held]

    @tool(reads_outcome=False, changes_data=False, decision=False)
    async def read_apart() -> dict:
        """Run the readers and wait for them."""

        async def one(runtime):
            cancelled_with_turn(runtime)
            await runtime.run("read")

        async def after():
            await pressed.wait()
            try:
                await one(reader(late, MemoryRecord()))
            except Refused as error:
                refused.append(str(error))

        await asyncio.gather(*(one(r) for r in under), after())
        return {}

    main = Runtime(
        model=ScriptedModel(
            [[function_call("read_apart", {}, call_id="c1")], [assistant_message("never")]]
        ),
        tools=[read_apart],
        instructions="You are a research assistant.",
        record=MemoryRecord(),
        disclosure=CellDisclosure(min_cell=5),
    )
    running = asyncio.create_task(main.run("go"))
    await asyncio.wait_for(asyncio.gather(*(h.entered.wait() for h in held)), 5)
    # the first reader's cancel hangs: the second is cancelled all the same
    hangs = asyncio.Event()
    first = under[0].cancel

    async def slow():
        await hangs.wait()
        await first()

    under[0].cancel = slow
    cancelling = asyncio.create_task(main.cancel())
    await asyncio.sleep(0)
    pressed.set()
    held[1].release.set()
    async with asyncio.timeout(5):
        while under[1].outcome is None:
            await asyncio.sleep(0)
    assert under[1].outcome.status == "cancelled" and not cancelling.done()
    hangs.set()
    await asyncio.sleep(0)
    held[0].release.set()
    await asyncio.wait_for(asyncio.gather(running, cancelling), 5)
    assert len(refused) == 1 and late.remaining_steps == 1
    assert main.outcome.status == "cancelled"
