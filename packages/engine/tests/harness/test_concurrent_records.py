"""Records that more than one piece of work writes stay whole: a put on a worker thread never
saves half of a change the event loop makes, and a tool call answers with the reason of its own
decision log entry, whatever entry another call recorded beside it."""

import threading
from typing import Any

from logos_contract.actions import ActionGroup, ActionType, PermissionPolicy, Presence, Preset
from pydantic import BaseModel

from logos_engine import Tool
from logos_engine.harness import ActionPipeline, Actor, HarnessTool, Workspace, bound_workspace
from logos_engine.harness.journal import HarnessState, Journal
from logos_engine.harness.loop import _wrapped

from .conftest import FakeCtx


class _Saving(FakeCtx):
    def __init__(self) -> None:
        super().__init__()
        self.saved: list[dict[str, Any]] = []

    def save_agent_state(self, name: str, value: dict[str, Any]) -> None:
        self.saved.append(value)


def test_a_put_from_a_worker_thread_saves_a_change_of_the_loop_whole_or_not_at_all():
    ctx = _Saving()
    journal = Journal(ctx, HarnessState())  # type: ignore[arg-type]
    ws = Workspace(ctx, journal)  # type: ignore[arg-type]
    putter = threading.Thread(target=lambda: ws.put("table", {"rows": 1}, Actor.code))
    with journal.changing() as state:
        state.pending = None
        state.attempts["greeting"] = 1
        putter.start()
        putter.join(timeout=0.2)  # the put waits for the change to be whole
        assert putter.is_alive()
        state.tried["greeting"] = ["set_greeting"]
    putter.join(timeout=2)
    assert not putter.is_alive()
    for saved in ctx.saved:  # every save holds all of the change or none of it
        assert ("greeting" in saved["attempts"]) == ("greeting" in saved["tried"])
    assert ctx.saved[-1]["versions"]["table"] == [{"rows": 1}]


def _two_writers_of_one_card() -> Any:
    ws = Workspace(FakeCtx())  # type: ignore[arg-type]
    ws.put("card", {"gaps": [], "split": None}, Actor.code)
    gate = threading.Barrier(2)

    def add_split() -> None:
        gate.wait()
        ws.update("card", lambda card: {**card, "split": "drawn"}, Actor.code)

    def add_gap() -> None:
        gate.wait()
        ws.update("card", lambda card: {**card, "gaps": [*card["gaps"], "one"]}, Actor.code)

    threads = [threading.Thread(target=add_split), threading.Thread(target=add_gap)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=2)
    return ws.get("card")


def test_an_update_never_loses_a_put_that_another_thread_makes_beside_it():
    """Two writers of one object, one of them a change of one field: whichever comes first, the
    other's field is still there afterwards. A get followed by a put loses one of them."""
    for _ in range(40):
        assert _two_writers_of_one_card() == {"gaps": ["one"], "split": "drawn"}


def test_an_update_of_an_object_that_was_never_put_changes_none():
    ws = Workspace(FakeCtx())  # type: ignore[arg-type]
    seen: list[Any] = []
    ws.update("card", lambda card: seen.append(card) or {"gaps": []}, Actor.code)
    assert seen == [None] and ws.get("card") == {"gaps": []}


class _Args(BaseModel):
    text: str


ASKED = ActionType(name="toy.set_note", group=ActionGroup.pinned)


async def test_a_call_answers_with_the_reason_of_its_own_entry():
    ctx = FakeCtx()
    ws = Workspace(ctx)  # type: ignore[arg-type]
    policy = PermissionPolicy(presets={"toy": Preset.milestones}, presence=Presence.away)
    noted: list[bool] = []

    def recheck() -> None:
        # another piece of work, on a worker thread, records an entry right after this call's
        if not noted:
            noted.append(True)
            other = threading.Thread(target=pipeline.leave_gap, args=("farewell", "a limit"))
            other.start()
            other.join()

    pipeline = ActionPipeline(ctx, ws, policy, "toy", [], recheck)  # type: ignore[arg-type]
    tool = Tool("set_note", "Set it.", _Args, lambda c, a: {"ok": True})
    wrapped = _wrapped(HarnessTool(tool, ASKED.name), ASKED, pipeline)
    with bound_workspace(ws):
        answer = await wrapped.run(ctx, _Args(text="x"))
    assert answer["outcome"] == "queued"
    assert "farewell" not in answer["reason"]  # the entry recorded after it is not its own
    assert pipeline.entries()[-1].reason.startswith("farewell is left as a gap")
