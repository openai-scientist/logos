"""A repair task knows what the item's earlier tasks tried and why they did not succeed."""

from dataclasses import replace
from typing import Any

from logos_contract.actions import PermissionPolicy, Presence, Preset

from logos_engine.harness import ActionPipeline, ItemState, ItemStatus, Workspace, work
from logos_engine.harness.journal import AttemptNote, HarnessState, Journal
from logos_engine.harness.loop import _EARLIER, _task
from logos_engine.testing import tool_reply
from logos_engine.testing.repair_script import task_items

from .test_loop import _selection_spec
from .toy_engine import GOOD_REPLIES, TOY, ToyCtx


class StoringCtx(ToyCtx):
    """A scripted context that keeps the step state it saves, as a run directory does."""

    def __init__(self, *args: Any, **kwargs: Any):
        super().__init__(*args, **kwargs)
        self.saved: dict[str, Any] = {}

    def save_agent_state(self, agent: str, state: dict[str, Any]) -> None:
        self.saved[agent] = state

    def load_step_state(self, name: str) -> dict[str, Any] | None:
        return self.saved.get(name)


def _tasks(ctx: ToyCtx, key: str) -> list[str]:
    """The repair task texts the model received for one item, in order."""
    found = []
    for messages, _ in ctx.llm.sent:
        task = messages[-1]["content"] if messages[-1]["role"] == "user" else ""
        for m in messages:
            if m["role"] == "user" and m["content"].startswith(f"Repair contract item {key}."):
                task = m["content"]
        if task.startswith(f"Repair contract item {key}.") and task not in found:
            found.append(task)
    return found


def _pipeline(ctx, ws, journal, presence) -> ActionPipeline:
    policy = PermissionPolicy(presets={"toy": Preset.milestones}, presence=presence)
    return ActionPipeline(ctx, ws, policy, "toy", [], lambda: None, journal)


async def test_the_second_task_of_an_item_still_red_shows_the_first_one():
    select = tool_reply(("select_set", {"ids": ["a"]}))
    finish = tool_reply(("finish", {"note": "asked the researcher to pick the set"}))
    ctx = ToyCtx([*GOOD_REPLIES, select, finish])
    ws = Workspace(ctx)
    journal = Journal(ctx, HarnessState(), persist=False)
    spec = _selection_spec()
    await work(ctx, spec, ws, _pipeline(ctx, ws, journal, Presence.away), journal)
    first = _tasks(ctx, "selection")
    assert len(first) == 1 and "Earlier attempts" not in first[0]
    assert journal.state.notes["selection"] == [
        AttemptNote(
            attempt=1,
            tools=["select_set"],
            state_after="red",
            reason_after="nothing is selected",
            note="asked the researcher to pick the set",
        )
    ]

    # the researcher answers; the item gets a second task
    journal.state.inbox.clear()
    ctx.llm = type(ctx.llm)([select, finish])
    await work(ctx, spec, ws, _pipeline(ctx, ws, journal, Presence.present), journal)
    second = _tasks(ctx, "selection")[0]
    assert "Earlier attempts at this item:" in second
    assert (
        "- attempt 1: tools select_set; after it the item was red (nothing is selected); "
        "note: asked the researcher to pick the set"
    ) in second
    assert "Do not repeat an approach that already failed" in second
    assert second.index("Contract status:") < second.index("Earlier attempts")


async def test_a_cannot_repair_reason_is_the_note_of_the_next_task():
    reasons = tool_reply(("cannot_repair", {"reason": "no tool writes this language"}))
    ctx = ToyCtx([reasons])  # never finishes: the turn limit ends the task
    ws = Workspace(ctx)
    journal = Journal(ctx, HarnessState(), persist=False)
    policy = PermissionPolicy(presets={"toy": Preset.co_work}, presence=Presence.present)
    pipeline = ActionPipeline(ctx, ws, policy, "toy", [], lambda: None)
    status = await work(ctx, replace(TOY, repair_turns=2), ws, pipeline, journal)
    assert status["greeting"].state is ItemState.needs_you
    notes = journal.state.notes["greeting"]
    assert [n.note for n in notes] == ["cannot repair: no tool writes this language"]
    task = _task(TOY, TOY.contract[0], status["greeting"], ws, notes)
    assert "note: cannot repair: no tool writes this language" in task


def test_the_section_is_capped_and_keeps_the_latest_attempts():
    ws = Workspace(ToyCtx([]))
    notes = [
        AttemptNote(
            attempt=n,
            tools=["set_greeting"],
            state_after="red",
            reason_after="greeting must start with Hello",
            note=f"try {n} " + "x" * 400,
        )
        for n in range(1, 21)
    ]
    status = replace_status(ws)
    task = _task(TOY, TOY.contract[0], status, ws, notes)
    start = task.index("Earlier attempts at this item:")
    section = task[start:]
    assert len(section) <= _EARLIER
    assert "- attempt 20:" in section and "- attempt 1:" not in section
    assert section.rstrip().endswith("call cannot_repair.")


def test_one_note_longer_than_the_cap_is_cut_but_the_section_still_fits():
    ws = Workspace(ToyCtx([]))
    notes = [AttemptNote(attempt=1, state_after="red", note="y" * 5_000)]
    task = _task(TOY, TOY.contract[0], replace_status(ws), ws, notes)
    section = task[task.index("Earlier attempts") :]
    assert len(section) <= _EARLIER and "- attempt 1: tools none;" in section


def replace_status(ws: Workspace) -> ItemStatus:
    return ItemStatus(key="greeting", state=ItemState.red, reason="greeting is missing")


async def test_the_notes_survive_a_save_and_reopen():
    ctx = StoringCtx(GOOD_REPLIES)
    journal = Journal.open(ctx)
    ws = Workspace(ctx, journal)
    policy = PermissionPolicy(presets={"toy": Preset.co_work}, presence=Presence.present)
    pipeline = ActionPipeline(ctx, ws, policy, "toy", [], lambda: None, journal)
    await work(ctx, TOY, ws, pipeline, journal)
    reopened = Journal.open(ctx)
    assert reopened.state.notes == journal.state.notes
    assert reopened.state.notes["greeting"] == [
        AttemptNote(attempt=1, tools=["set_greeting"], state_after="green", note="done")
    ]


def test_an_item_that_states_its_own_task_opens_with_it_and_keeps_the_rest():
    ws = Workspace(ToyCtx([]))
    own = replace(TOY.contract[0], task=lambda _ws: "Judge the greeting with the researcher.")
    task = _task(TOY, own, replace_status(ws), ws)
    assert task.startswith("Judge the greeting with the researcher.\n")
    assert "Repair contract item" not in task and "Contract status:" in task
    assert "\nTask of contract item greeting.\n" in task, "the item still stands on its own line"
    assert task_items(task) == ["greeting"], "a scripted agent still finds the item"
    assert "Reason it is not met: greeting is missing" in task
    # positive control: an item with no task of its own, or an empty one, keeps the repair words
    for item in (TOY.contract[0], replace(TOY.contract[0], task=lambda _ws: "  ")):
        assert _task(TOY, item, replace_status(ws), ws).startswith(
            "Repair contract item greeting.\n"
        )
