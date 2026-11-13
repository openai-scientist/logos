import json
from dataclasses import replace

import pytest
from logos_contract.actions import ActionType, Level, PermissionPolicy, Presence, Preset
from pydantic import BaseModel

from logos_engine.agent import Tool
from logos_engine.harness import (
    ActionPipeline,
    Actor,
    CheckResult,
    ContractItem,
    HarnessSettings,
    HarnessTool,
    InboxKind,
    ItemState,
    Outcome,
    Workspace,
    current_workspace,
    work,
)
from logos_engine.harness.journal import HarnessState, Journal
from logos_engine.harness.loop import LIMIT_GAP, _wrapped
from logos_engine.harness.spec import _gaps, to_engine_spec
from logos_engine.spec import SpecError
from logos_engine.testing import tool_reply

from .toy_engine import (
    FINISH,
    GIVE_UP_REPLIES,
    GOOD_REPLIES,
    PINNED_REPLIES,
    SELECT_SET,
    SET_GREETING,
    STUBBORN_REPLIES,
    TOY,
    TOY_SPEC_PRELUDE_ONLY,
    TOY_WITH_PINNED,
    GreetingArgs,
    SelectArgs,
    ToyCtx,
    set_greeting_tool,
)


def _pipeline(ctx, ws, preset=Preset.co_work, presence=Presence.present) -> ActionPipeline:
    policy = PermissionPolicy(presets={"toy": preset}, presence=presence)
    return ActionPipeline(ctx, ws, policy, "toy", [], lambda: None)


@pytest.fixture
def toy_ctx() -> ToyCtx:
    return ToyCtx(GOOD_REPLIES, budget=2_000)


async def test_red_item_is_repaired_and_trace_shows_it(toy_ctx):
    ws = Workspace(toy_ctx)
    pipeline = _pipeline(toy_ctx, ws)
    status = await work(toy_ctx, TOY, ws, pipeline)
    assert status["greeting"].state is ItemState.green
    assert [e["type"] for e in toy_ctx.events if e["type"].endswith(".item")] == [
        "toy.item",
        "toy.item",
    ]
    assert [e["state"] for e in toy_ctx.events if e["type"] == "toy.item"] == ["red", "green"]
    assert status["greeting"].spent_tokens > 0
    assert [(e.action, e.outcome) for e in pipeline.entries()] == [
        ("toy.set_greeting", Outcome.done)
    ]


async def test_item_that_never_greens_goes_to_the_researcher_after_its_attempts():
    ctx = ToyCtx(STUBBORN_REPLIES)
    ws = Workspace(ctx)
    pipeline = _pipeline(ctx, ws)
    journal = Journal(ctx, HarnessState(), persist=False)
    status = await work(ctx, TOY, ws, pipeline, journal)
    assert status["greeting"].state is ItemState.needs_you
    assert journal.state.attempts == {"greeting": 3}
    assert 0 < status["greeting"].spent_tokens < 200  # stopped before its 0.2 share of 1000
    item = pipeline.inbox()[-1]
    assert item.kind is InboxKind.needs_you and "greeting is missing" in item.question
    assert item.why.startswith("It stayed unmet after 3 repair tasks.")
    assert [e["type"] for e in ctx.events[-2:]] == ["toy.item", "toy.inbox_item"]
    assert ctx.events[-2]["state"] == "needs_you"


async def test_an_item_that_spends_its_share_goes_to_the_researcher():
    ctx = ToyCtx(STUBBORN_REPLIES)
    ctx.settings = HarnessSettings(item_max_attempts=100)
    ws = Workspace(ctx)
    pipeline = _pipeline(ctx, ws)
    status = await work(ctx, TOY, ws, pipeline)
    assert status["greeting"].state is ItemState.needs_you
    assert status["greeting"].spent_tokens >= 200
    assert pipeline.inbox()[-1].why.startswith("It spent its share of the run budget.")


async def test_the_agent_can_hand_an_item_to_the_researcher_at_once():
    ctx = ToyCtx(GIVE_UP_REPLIES)
    ws = Workspace(ctx)
    pipeline = _pipeline(ctx, ws)
    status = await work(ctx, TOY, ws, pipeline)
    reason = "no tool can write a greeting in this language"
    assert status["greeting"].state is ItemState.needs_you and status["greeting"].reason == reason
    assert ctx.llm_calls == 2
    assert pipeline.inbox()[-1].question == (
        f"Greeting is not finished. What the agent reported: {reason}"
    )
    assert pipeline.inbox()[-1].why == "The agent said its tools cannot repair it."


async def test_a_give_up_the_item_refuses_is_not_recorded_and_the_item_stays_for_repair():
    ctx = ToyCtx(GIVE_UP_REPLIES)
    ws = Workspace(ctx)
    pipeline = _pipeline(ctx, ws)
    journal = Journal(ctx, HarnessState(), persist=False)
    item = replace(TOY.contract[0], give_up_refusal=lambda _ws: "a round is free: search again")
    status = await work(
        ctx, replace(TOY, contract=[item, *TOY.contract[1:]]), ws, pipeline, journal
    )
    assert journal.state.attempts == {"greeting": 3} and journal.state.cannot_repair == ""
    assert status["greeting"].state is ItemState.needs_you
    assert pipeline.inbox()[-1].why.startswith("It stayed unmet after 3 repair tasks.")


async def test_a_give_up_the_item_allows_is_recorded():
    ctx = ToyCtx(GIVE_UP_REPLIES)
    ws = Workspace(ctx)
    pipeline = _pipeline(ctx, ws)
    item = replace(TOY.contract[0], give_up_refusal=lambda _ws: "")
    await work(ctx, replace(TOY, contract=[item, *TOY.contract[1:]]), ws, pipeline)
    assert pipeline.inbox()[-1].why == "The agent said its tools cannot repair it."


async def test_the_question_about_a_stuck_item_says_what_it_means_for_the_researcher():
    ctx = ToyCtx(GIVE_UP_REPLIES)
    ws = Workspace(ctx)
    pipeline = _pipeline(ctx, ws)
    item = replace(TOY.contract[0], if_stuck="The stage cannot end well without it.")
    await work(ctx, replace(TOY, contract=[item, *TOY.contract[1:]]), ws, pipeline)
    assert pipeline.inbox()[-1].question.endswith("The stage cannot end well without it.")


async def test_a_last_resort_that_changes_nothing_leaves_the_question_to_the_researcher():
    ctx = ToyCtx(GIVE_UP_REPLIES)
    ws = Workspace(ctx)
    pipeline = _pipeline(ctx, ws)
    tried = []

    def last_resort(_ws):
        tried.append(True)
        return False

    item = replace(TOY.contract[0], last_resort=last_resort)
    status = await work(ctx, replace(TOY, contract=[item, *TOY.contract[1:]]), ws, pipeline)
    assert tried == [True] and status["greeting"].state is ItemState.needs_you


async def test_the_question_about_a_stuck_item_says_what_its_stage_says_is_missing():
    ctx = ToyCtx(GIVE_UP_REPLIES)
    ws = Workspace(ctx)
    pipeline = _pipeline(ctx, ws)
    item = replace(TOY.contract[0], plain_gap=lambda _ws: "The greeting has no words yet.")
    await work(ctx, replace(TOY, contract=[item, *TOY.contract[1:]]), ws, pipeline)
    assert "What is missing: The greeting has no words yet." in pipeline.inbox()[-1].question


async def test_a_last_resort_that_settles_the_item_asks_the_researcher_nothing():
    ctx = ToyCtx(GIVE_UP_REPLIES)
    ws = Workspace(ctx)
    pipeline = _pipeline(ctx, ws)
    settled = []

    def check(_ws):
        return CheckResult(bool(settled), "no greeting yet")

    def last_resort(_ws):
        settled.append(True)
        return True

    item = replace(TOY.contract[0], check=check, last_resort=last_resort)
    status = await work(ctx, replace(TOY, contract=[item, *TOY.contract[1:]]), ws, pipeline)
    assert status["greeting"].state is ItemState.green
    assert not [i for i in pipeline.inbox() if i.object_ref == "greeting"]


LIMIT = "the search ran its limit of 3 rounds"


async def test_an_item_a_stage_limit_keeps_unmet_is_left_as_a_gap_by_code_without_a_question():
    ctx = ToyCtx(GIVE_UP_REPLIES)
    ws = Workspace(ctx)
    pipeline = _pipeline(ctx, ws)
    journal = Journal(ctx, HarnessState(), persist=False)
    item = replace(TOY.contract[0], limit_reached=lambda _ws: LIMIT)
    status = await work(
        ctx, replace(TOY, contract=[item, *TOY.contract[1:]]), ws, pipeline, journal
    )
    left = status["greeting"]
    assert left.state is ItemState.red
    assert left.reason == f"greeting is missing; {LIMIT}; {LIMIT_GAP}"
    assert not [i for i in pipeline.inbox() if i.kind is InboxKind.needs_you]
    assert ctx.llm_calls == 2  # one repair task: the item gets no further task
    assert journal.state.limited == {"greeting": LIMIT}
    entry = pipeline.entries()[-1]
    assert (entry.action, entry.actor, entry.outcome, entry.chosen) == (
        "toy.repair",
        Actor.code,
        Outcome.done,
        "leave",
    )
    assert LIMIT in entry.reason
    item_events = [e for e in ctx.events if e["type"] == "toy.item"]
    assert (item_events[-1]["state"], item_events[-1]["reason"]) == ("red", left.reason)
    assert _gaps(journal.state) == [f"greeting: {left.reason}"]


async def test_an_unmet_item_with_no_limit_reached_still_goes_to_the_researcher():
    ctx = ToyCtx(GIVE_UP_REPLIES)
    ws = Workspace(ctx)
    pipeline = _pipeline(ctx, ws)
    journal = Journal(ctx, HarnessState(), persist=False)
    item = replace(TOY.contract[0], limit_reached=lambda _ws: "")
    status = await work(
        ctx, replace(TOY, contract=[item, *TOY.contract[1:]]), ws, pipeline, journal
    )
    assert status["greeting"].state is ItemState.needs_you
    assert pipeline.inbox()[-1].kind is InboxKind.needs_you
    assert journal.state.limited == {}
    assert not [e for e in pipeline.entries() if e.actor is Actor.code]


async def test_an_item_that_waits_for_an_unmet_item_gets_no_repair_task():
    ctx = ToyCtx(GIVE_UP_REPLIES)
    ws = Workspace(ctx)
    waits = ContractItem(
        "farewell", "farewell", lambda ws: CheckResult(False, "no greeting yet"), ("greeting",)
    )
    spec = replace(TOY, contract=[*TOY.contract, waits])
    status = await work(ctx, spec, ws, _pipeline(ctx, ws))
    assert status["greeting"].state is ItemState.needs_you
    assert status["farewell"].state is ItemState.red
    assert ctx.llm_calls == 2  # the give-up task of greeting only


def test_an_item_may_not_require_an_unknown_item():
    waits = ContractItem("farewell", "farewell", lambda ws: CheckResult(True), ("nothing",))
    with pytest.raises(SpecError, match="requires unknown items: nothing"):
        to_engine_spec(replace(TOY, contract=[*TOY.contract, waits]))


async def test_a_repair_task_shows_the_object_the_contract_and_the_builtin_tools(toy_ctx):
    ws = Workspace(toy_ctx)
    ws.put("greeting", {"text": "Hi"}, Actor.code)
    await work(toy_ctx, TOY, ws, _pipeline(toy_ctx, ws))
    messages, tools = toy_ctx.llm.sent[0]
    task = messages[1]["content"]
    assert "Current value of greeting: <<outside:" in task
    assert '{"text": "Hi"}\n<<end:' in task
    assert "- greeting: red (greeting must start with Hello)" in task
    assert "Objects in the workspace: greeting" in task
    assert {"read_object", "contract_status", "cannot_repair", "set_greeting"} <= set(tools)


async def test_a_repair_task_starts_with_the_text_every_task_shares_and_marks_a_cut_value(toy_ctx):
    ws = Workspace(toy_ctx)
    ws.put("greeting", {"text": "Hi" * 2_000}, Actor.code)
    await work(toy_ctx, TOY, ws, _pipeline(toy_ctx, ws))
    task = toy_ctx.llm.sent[0][0][1]["content"]
    assert task.index("do not read them again") < task.index("Reason it is not met")
    assert task.index("Objects in the workspace") < task.index("Reason it is not met")
    assert "[cut: 4012 characters in all; read_object gives the rest]" in task


async def test_a_repair_task_carries_the_guidance_lines_of_the_run():
    lines = ["Known risk R1: control the baseline.", 7, " "]
    ctx = ToyCtx(GOOD_REPLIES, params={"guidance": lines})
    ws = Workspace(ctx)
    ws.put("greeting", {"text": "Hi"}, Actor.code)
    await work(ctx, TOY, ws, _pipeline(ctx, ws))
    task = ctx.llm.sent[0][0][1]["content"]
    assert "Guidance from the research lead:\n- Known risk R1: control the baseline.\n" in task
    assert task.count("\n- ") >= 1 and "- 7" not in task


async def test_a_repair_task_without_guidance_has_no_guidance_block():
    ctx = ToyCtx(GOOD_REPLIES)
    ws = Workspace(ctx)
    ws.put("greeting", {"text": "Hi"}, Actor.code)
    await work(ctx, TOY, ws, _pipeline(ctx, ws))
    assert "Guidance from the research lead" not in ctx.llm.sent[0][0][1]["content"]


async def test_the_prelude_runs_once_across_reruns():
    ctx = ToyCtx(GOOD_REPLIES)
    journal = Journal(ctx, HarnessState(), persist=False)
    for _ in range(2):
        ws = Workspace(ctx, journal)
        await work(ctx, TOY_SPEC_PRELUDE_ONLY, ws, _pipeline(ctx, ws), journal)
    assert ws.history("greeting") == [1]


async def test_recover_runs_on_every_start_after_the_prelude_and_before_the_contract_check():
    ctx = ToyCtx(GOOD_REPLIES)
    journal = Journal(ctx, HarnessState(), persist=False)
    order: list[str] = []

    def prelude(ctx, ws):
        order.append("prelude")

    def recover(ctx, ws):
        order.append("recover")
        ws.put("greeting", {"text": "Hello from recover"}, Actor.code)

    spec = replace(TOY, prelude=[prelude], recover=recover, tools=[])
    for _ in range(2):
        ws = Workspace(ctx, journal)
        status = await work(ctx, spec, ws, _pipeline(ctx, ws), journal)
    assert order == ["prelude", "recover", "recover"]  # the prelude once, recover at each start
    assert status["greeting"].state is ItemState.green and ctx.llm_calls == 0


async def test_prelude_alone_can_satisfy_the_contract(toy_ctx):
    ws = Workspace(toy_ctx)
    status = await work(toy_ctx, TOY_SPEC_PRELUDE_ONLY, ws, _pipeline(toy_ctx, ws))
    assert all(s.state is ItemState.green for s in status.values()) and toy_ctx.llm_calls == 0


async def test_the_prelude_runs_off_the_event_loop_so_it_may_wait_on_the_platform(toy_ctx):
    """A prelude step may block on a Platform call (a runner job, an upload) that the event loop
    serves; run on the loop, that wait would never end."""
    import asyncio

    loop = asyncio.get_running_loop()

    def waits_on_the_loop(ctx, ws):
        async def platform_call():
            return "answered"

        found = asyncio.run_coroutine_threadsafe(platform_call(), loop).result(timeout=5)
        ws.put("greeting", found, Actor.code)

    spec = replace(TOY_SPEC_PRELUDE_ONLY, prelude=[waits_on_the_loop])
    ws = Workspace(toy_ctx)
    await asyncio.wait_for(work(toy_ctx, spec, ws, _pipeline(toy_ctx, ws)), timeout=10)
    assert ws.get("greeting") == "answered"


async def test_a_queued_pinned_action_returns_its_outcome_to_the_agent():
    ctx = ToyCtx(PINNED_REPLIES)
    ws = Workspace(ctx)
    pipeline = _pipeline(ctx, ws, Preset.milestones, Presence.away)
    status = await work(ctx, TOY_WITH_PINNED, ws, pipeline)
    assert status["greeting"].state is ItemState.green
    assert ws.get("selection") is None  # queued: the tool body did not run
    assert [e.outcome for e in pipeline.entries()] == [Outcome.done, Outcome.queued]
    assert pipeline.inbox()[0].kind is InboxKind.question
    replies = [m["content"] for sent, _ in ctx.llm.sent for m in sent if m.get("role") == "tool"]
    assert any('"outcome": "queued"' in r and "do not call it again" in r for r in replies)


def _check_selection(ws: Workspace) -> CheckResult:
    return CheckResult(ws.get("selection") is not None, "nothing is selected")


async def test_an_item_waiting_on_a_queued_pinned_action_gets_no_further_task():
    spec = replace(
        TOY_WITH_PINNED,
        contract=[*TOY.contract, ContractItem("selection", "selection", _check_selection)],
    )
    replies = [tool_reply(("select_set", {"ids": ["a"]})), tool_reply(FINISH)]
    ctx = ToyCtx([*GOOD_REPLIES, *replies])
    ws = Workspace(ctx)
    journal = Journal(ctx, HarnessState(), persist=False)
    pipeline = _pipeline(ctx, ws, Preset.milestones, Presence.away)
    status = await work(ctx, spec, ws, pipeline, journal)
    assert status["selection"].state is ItemState.red  # only the researcher can settle it
    assert journal.state.attempts["selection"] == 1
    assert journal.state.waiting == {"selection": [SELECT_SET.name]}
    assert [i.kind for i in pipeline.inbox()] == [InboxKind.question]  # no needs-you item


async def test_finish_is_accepted_when_the_task_queued_an_action_for_the_researcher():
    replies = [tool_reply(("select_set", {"ids": ["a"]})), tool_reply(FINISH)]
    ctx = ToyCtx([*GOOD_REPLIES, *replies])
    ws = Workspace(ctx)
    pipeline = _pipeline(ctx, ws, Preset.milestones, Presence.away)
    status = await work(ctx, _selection_spec(), ws, pipeline)
    assert status["selection"].state is ItemState.red
    # the finish call ended the task: no rejection came back and no model call was left over
    assert ctx.llm_calls == len(GOOD_REPLIES) + len(replies)
    answers = [m["content"] for sent, _ in ctx.llm.sent for m in sent if m.get("role") == "tool"]
    assert not any("nothing is selected" in a for a in answers)
    assert [i.kind for i in pipeline.inbox()] == [InboxKind.question]
    assert [e.outcome for e in pipeline.entries() if e.outcome is Outcome.queued] == [
        Outcome.queued
    ]


def _selection_spec():
    return replace(
        TOY_WITH_PINNED,
        contract=[*TOY.contract, ContractItem("selection", "selection", _check_selection)],
    )


async def test_an_item_gets_a_task_again_once_its_queued_action_is_answered():
    select = tool_reply(("select_set", {"ids": ["a"]}))
    ctx = ToyCtx([*GOOD_REPLIES, select, tool_reply(FINISH)])
    ws = Workspace(ctx)
    journal = Journal(ctx, HarnessState(), persist=False)
    away = PermissionPolicy(presets={"toy": Preset.milestones}, presence=Presence.away)
    pipeline = ActionPipeline(ctx, ws, away, "toy", [], lambda: None, journal)
    spec = _selection_spec()
    await work(ctx, spec, ws, pipeline, journal)
    assert journal.state.waiting == {"selection": [SELECT_SET.name]}
    # still unanswered: a rerun gives it no task
    await work(ctx, spec, ws, pipeline, journal)
    assert journal.state.attempts["selection"] == 1
    # the researcher answers the question; the rerun repairs the item and drops the wait
    journal.state.inbox.clear()
    ctx.llm = type(ctx.llm)([select, tool_reply(FINISH)])
    here = PermissionPolicy(presets={"toy": Preset.milestones}, presence=Presence.present)
    pipeline = ActionPipeline(ctx, ws, here, "toy", [], lambda: None, journal)
    status = await work(ctx, spec, ws, pipeline, journal)
    assert journal.state.attempts["selection"] == 2
    assert status["selection"].state is ItemState.green and journal.state.waiting == {}


async def test_an_old_journal_without_entries_before_waits_on_no_action():
    ctx = ToyCtx(PINNED_REPLIES)
    ws = Workspace(ctx)
    journal = Journal(ctx, HarnessState(), persist=False)
    pipeline = _pipeline(ctx, ws, Preset.milestones, Presence.away)
    await work(ctx, TOY_WITH_PINNED, ws, pipeline, journal)  # queues one action in the log
    assert any(e.outcome is Outcome.queued for e in pipeline.entries())
    # a task cut before the field existed: the log holds other tasks' queued actions
    spec = _selection_spec()
    ctx.llm = type(ctx.llm)([tool_reply(FINISH)])
    journal.state.pending = {
        "item": "selection",
        "attempt": 1,
        "task": "repair",
        "max_tokens": 500,
        "used_before": ctx.budget.used,
    }
    await work(ctx, spec, ws, pipeline, journal)
    assert journal.state.waiting == {}


async def test_an_exhausted_run_budget_stops_the_loop():
    ctx = ToyCtx(GOOD_REPLIES, budget=0)
    ws = Workspace(ctx)
    status = await work(ctx, TOY, ws, _pipeline(ctx, ws))
    assert status["greeting"].state is ItemState.red and ctx.llm_calls == 0


def test_reading_a_contract_object_not_yet_written_is_not_an_error(toy_ctx):
    from logos_engine.harness.loop import _builtins, _ReadArgs

    read = next(t for t in _builtins(TOY, Workspace(toy_ctx), []) if t.name == "read_object")
    assert read.run(toy_ctx, _ReadArgs(name="greeting"))["value"] is None
    assert "error" in read.run(toy_ctx, _ReadArgs(name="nothing"))


def test_a_long_object_is_read_whole_in_parts_and_nothing_is_lost(toy_ctx):
    from logos_engine.harness.loop import _builtins, _ReadArgs

    ws = Workspace(toy_ctx)
    columns = [f"column_{i}" for i in range(2000)]
    ws.put("long", {"columns": columns}, Actor.code)
    read = next(t for t in _builtins(TOY, ws, []) if t.name == "read_object")
    first = read.run(toy_ctx, _ReadArgs(name="long"))
    assert first["truncated"] is True and "column_1999" not in first["value"]
    text, offset, reads = first["value"], first["next_offset"], 1
    while offset is not None:
        part = read.run(toy_ctx, _ReadArgs(name="long", offset=offset))
        text, offset, reads = text + part["value"], part.get("next_offset"), reads + 1
    assert json.loads(text) == {"columns": columns}
    assert reads > 1 and "truncated" not in part


def test_an_agent_view_is_what_read_object_shows_and_code_keeps_the_stored_value(toy_ctx):
    from logos_engine.harness.loop import _builtins, _ReadArgs

    spec = replace(TOY, agent_views={"secret": lambda ws, value: {"answer": None}})
    ws = Workspace(toy_ctx)
    ws.put("secret", {"answer": 42}, Actor.code)
    ws.put("greeting", {"text": "Hello"}, Actor.code)
    read = next(t for t in _builtins(spec, ws, []) if t.name == "read_object")
    assert read.run(toy_ctx, _ReadArgs(name="secret"))["value"] == '{"answer": null}'
    assert "Hello" in read.run(toy_ctx, _ReadArgs(name="greeting"))["value"]  # no view declared
    assert ws.get("secret") == {"answer": 42}


def test_with_views_only_an_object_with_no_view_cannot_be_read_and_is_not_listed(toy_ctx):
    from logos_engine.harness.loop import _builtins, _ReadArgs

    views = {"greeting": lambda ws, value: {"text": "shown"}}
    spec = replace(TOY, agent_views=views, views_only=True)
    ws = Workspace(toy_ctx)
    ws.put("secret", {"answer": 42}, Actor.code)
    ws.put("greeting", {"text": "Hello"}, Actor.code)
    read = next(t for t in _builtins(spec, ws, []) if t.name == "read_object")
    refused = read.run(toy_ctx, _ReadArgs(name="secret"))
    assert "value" not in refused and refused["objects"] == ["greeting"]
    assert read.run(toy_ctx, _ReadArgs(name="greeting"))["value"] == '{"text": "shown"}'
    # positive control: the same object with no such declaration reads as stored
    open_read = next(
        t for t in _builtins(replace(TOY, agent_views=views), ws, []) if t.name == "read_object"
    )
    assert "42" in open_read.run(toy_ctx, _ReadArgs(name="secret"))["value"]


def test_a_repair_task_shows_the_view_of_its_object_and_not_the_stored_value(toy_ctx):
    from logos_engine.harness.contract import ItemStatus
    from logos_engine.harness.loop import _task

    item = TOY.contract[0]
    obj = item.covers.partition(".")[0]
    ws = Workspace(toy_ctx)
    ws.put(obj, {"answer": 987654}, Actor.code)
    status = ItemStatus(key=item.key, state=ItemState.red, reason="x")
    assert "987654" in _task(TOY, item, status, ws)  # positive control: no view, the stored value
    spec = replace(TOY, agent_views={obj: lambda ws, value: {"answer": None}})
    assert "987654" not in _task(spec, item, status, ws)


def test_a_hidden_object_cannot_be_read_and_is_not_listed(toy_ctx):
    from logos_engine.harness.contract import ItemStatus
    from logos_engine.harness.loop import _builtins, _ReadArgs, _task

    spec = replace(TOY, hidden=frozenset({"secret"}))
    ws = Workspace(toy_ctx)
    ws.put("secret", {"answer": 42}, Actor.code)
    ws.put("greeting", {"text": "Hello"}, Actor.code)
    # positive control: without the declaration the object reads
    open_read = next(t for t in _builtins(TOY, ws, []) if t.name == "read_object")
    assert "42" in open_read.run(toy_ctx, _ReadArgs(name="secret"))["value"]
    read = next(t for t in _builtins(spec, ws, []) if t.name == "read_object")
    refused = read.run(toy_ctx, _ReadArgs(name="secret"))
    assert "value" not in refused and "secret" not in refused["objects"]
    assert "greeting" in refused["objects"]
    assert "Hello" in read.run(toy_ctx, _ReadArgs(name="greeting"))["value"]
    assert ws.get("secret") == {"answer": 42}  # code still reads it
    item = spec.contract[0]
    status = ItemStatus(key=item.key, state=ItemState.red, reason="x")
    assert "secret" in _task(TOY, item, status, ws)
    assert "secret" not in _task(spec, item, status, ws)


class _PutArgs(BaseModel):
    name: str


def _put(ctx, args: _PutArgs) -> dict:
    current_workspace().put(args.name, {"done": True}, Actor.agent)
    return {"ok": True}


def _present(name: str):
    def check(ws: Workspace) -> CheckResult:
        return CheckResult(ws.get(name) is not None, f"{name} is missing")

    return check


async def test_three_red_items_turn_green_with_one_repair_task_each():
    put = ActionType(name="toy.put", group="read_compute")
    spec = replace(
        TOY,
        contract=[ContractItem(n, n, _present(n)) for n in ("a", "b", "c")],
        tools=[HarnessTool(Tool("put", "Write an object.", _PutArgs, _put), put.name)],
        actions={put.name: put},
    )
    replies = []
    for name in ("a", "b", "c"):
        replies += [tool_reply(("put", {"name": name})), tool_reply(FINISH)]
    ctx = ToyCtx(replies, budget=10_000)
    ws = Workspace(ctx)
    journal = Journal(ctx, HarnessState(), persist=False)
    status = await work(ctx, spec, ws, _pipeline(ctx, ws), journal)
    assert {k: s.state for k, s in status.items()} == dict.fromkeys("abc", ItemState.green)
    assert journal.state.attempts == {"a": 1, "b": 1, "c": 1}
    items = [(e["key"], e["state"]) for e in ctx.events if e["type"] == "toy.item"]
    assert items == [
        ("a", "red"),
        ("b", "red"),
        ("c", "red"),
        ("a", "green"),
        ("b", "green"),
        ("c", "green"),
    ]


async def test_a_tool_that_answers_an_error_is_refused_and_the_agent_reads_its_answer(toy_ctx):
    ws = Workspace(toy_ctx)
    pipeline = _pipeline(toy_ctx, ws, Preset.autopilot, Presence.present)

    def refuses(_ctx, _args):
        return {"error": "the step stands"}

    held = HarnessTool(replace(set_greeting_tool, run=refuses), SET_GREETING.name)
    answer = await _wrapped(held, SET_GREETING, pipeline).run(toy_ctx, GreetingArgs(text="hi"))
    assert answer == {"error": "the step stands"}
    (entry,) = pipeline.entries()
    assert entry.outcome is Outcome.refused and entry.reason == "the step stands"


async def test_a_tool_hint_raises_the_level_of_its_call():
    ask = HarnessTool(set_greeting_tool, SET_GREETING.name, hint=lambda _: Level.must_ask)
    hinted = replace(TOY, tools=[ask])
    ctx = ToyCtx(GOOD_REPLIES)
    ws = Workspace(ctx)
    pipeline = _pipeline(ctx, ws, Preset.autopilot, Presence.away)
    status = await work(ctx, hinted, ws, pipeline)
    assert ws.get("greeting") is None  # autopilot runs it alone; the hint made it a question
    assert [e.outcome for e in pipeline.entries()][:1] == [Outcome.queued]
    assert status["greeting"].state in (ItemState.red, ItemState.needs_you)


async def test_a_call_without_a_hint_keeps_the_level_of_the_preset():
    ctx = ToyCtx(GOOD_REPLIES)
    ws = Workspace(ctx)
    pipeline = _pipeline(ctx, ws, Preset.autopilot, Presence.away)
    await work(ctx, TOY, ws, pipeline)
    assert ws.get("greeting") == {"text": "Hello world"}


def test_the_workspace_exposes_the_context_of_its_run(toy_ctx):
    assert Workspace(toy_ctx).ctx is toy_ctx


async def test_the_repair_turn_limit_of_the_spec_reaches_the_agent():
    from dataclasses import replace as with_fields

    ctx = ToyCtx([tool_reply(("set_greeting", {"text": "nope"}))])  # never finishes
    ctx.settings = HarnessSettings(item_max_attempts=1)
    ws = Workspace(ctx)
    await work(ctx, with_fields(TOY, repair_turns=3), ws, _pipeline(ctx, ws))
    assert ctx.llm.calls == 3


def _by_code_spec(call):
    item = ContractItem("greeting", "greeting", TOY.contract[0].check, by_code=call)
    return replace(TOY, contract=[item])


async def test_an_item_with_a_call_by_code_is_repaired_with_no_agent_task():
    ctx = ToyCtx([])
    ws = Workspace(ctx)
    pipeline = _pipeline(ctx, ws)
    spec = _by_code_spec(lambda ws: ("set_greeting", GreetingArgs(text="Hello by code")))
    status = await work(ctx, spec, ws, pipeline)
    assert status["greeting"].state is ItemState.green and ctx.llm_calls == 0
    assert [(e.action, e.outcome) for e in pipeline.entries()] == [
        ("toy.set_greeting", Outcome.done)
    ]


async def test_a_call_by_code_that_does_not_repair_the_item_is_not_repeated_and_the_agent_follows():
    calls: list[int] = []

    def wrong(ws):
        calls.append(1)
        return "set_greeting", GreetingArgs(text="Goodbye")

    ctx = ToyCtx(GOOD_REPLIES)
    ws = Workspace(ctx)
    pipeline = _pipeline(ctx, ws)
    status = await work(ctx, _by_code_spec(wrong), ws, pipeline)
    assert status["greeting"].state is ItemState.green and ctx.llm_calls > 0
    # one call per reason the item was red for (missing, then wrong), then the agent's call
    assert [e.action for e in pipeline.entries()].count("toy.set_greeting") == 3
    assert len(calls) == 2


async def test_a_call_by_code_keeps_the_permission_level_of_its_action():
    ctx = ToyCtx([])
    ws = Workspace(ctx)
    item = ContractItem(
        "greeting",
        "greeting",
        TOY.contract[0].check,
        by_code=lambda ws: ("select_set", SelectArgs(ids=["a"])),
    )
    pipeline = _pipeline(ctx, ws, presence=Presence.away)
    journal = Journal(ctx, HarnessState(), persist=False)
    await work(ctx, replace(TOY_WITH_PINNED, contract=[item]), ws, pipeline, journal)
    assert ctx.llm_calls == 0
    assert [(e.action, e.outcome) for e in pipeline.entries()] == [
        ("toy.select_set", Outcome.queued)
    ]
    assert journal.state.waiting == {"greeting": ["toy.select_set"]}


def test_a_repair_task_carries_the_draft_code_built_for_its_item(toy_ctx):
    from logos_engine.harness.contract import ItemStatus
    from logos_engine.harness.loop import _task

    item = TOY.contract[0]
    ws = Workspace(toy_ctx)
    status = ItemStatus(key=item.key, state=ItemState.red, reason="x")
    assert "Draft of" not in _task(TOY, item, status, ws)  # an item with no draft adds no lines
    drafted = replace(item, draft=lambda _ws: "levels of a column: Hybrid (some remote)")
    spec = replace(TOY, contract=[drafted, *TOY.contract[1:]])
    task = _task(spec, drafted, status, ws)
    assert f"Draft of {item.key}" in task and "Hybrid (some remote)" in task
    empty = replace(item, draft=lambda _ws: "  ")
    assert "Draft of" not in _task(spec, empty, status, ws)


def test_read_object_reads_several_objects_in_one_call_and_lists_the_objects_for_a_wrong_name(
    toy_ctx,
):
    from logos_engine.harness.loop import _builtins, _ReadArgs

    ws = Workspace(toy_ctx)
    ws.put("greeting", {"text": "Hello"}, Actor.code)
    ws.put("other", {"n": 1}, Actor.code)
    read = next(t for t in _builtins(TOY, ws, []) if t.name == "read_object")
    got = read.run(toy_ctx, _ReadArgs(names=["greeting", "other", "greeting"]))["objects"]
    assert [o["name"] for o in got] == ["greeting", "other"]  # a repeated name reads once
    assert "Hello" in got[0]["value"] and '"n": 1' in got[1]["value"]
    both = read.run(toy_ctx, _ReadArgs(name="greeting", names=["other"]))["objects"]
    assert [o["name"] for o in both] == ["greeting", "other"]  # name and names read together
    joined = read.run(toy_ctx, _ReadArgs(name="greeting, other"))["objects"]
    assert [o["name"] for o in joined] == ["greeting", "other"]  # a comma separates two names
    assert read.run(toy_ctx, _ReadArgs(name="greeting"))["name"] == "greeting"  # one stays one
    assert read.run(toy_ctx, _ReadArgs(names=["nothing"]))["objects"][0]["objects"] == [
        "greeting",
        "other",
    ]  # an unknown name is refused with the objects that exist


async def test_a_call_by_code_is_entered_with_code_as_its_actor_and_the_agents_call_with_agent():
    def wrong(ws):
        return "set_greeting", GreetingArgs(text="Goodbye")

    ctx = ToyCtx(GOOD_REPLIES)
    ws = Workspace(ctx)
    pipeline = _pipeline(ctx, ws)
    await work(ctx, _by_code_spec(wrong), ws, pipeline)
    actors = [e.actor for e in pipeline.entries() if e.action == "toy.set_greeting"]
    # two calls by code (missing, then wrong), then the agent's own call
    assert actors == [Actor.code, Actor.code, Actor.agent]
