from dataclasses import replace

import pytest
from logos_contract.actions import Level, PermissionPolicy, Presence, Preset

from logos_engine.harness import (
    ActionPipeline,
    Actor,
    ContractItem,
    HarnessSettings,
    HarnessTool,
    InboxKind,
    ItemState,
    Outcome,
    Workspace,
    work,
)
from logos_engine.harness.journal import HarnessState, Journal
from logos_engine.harness.loop import LIMIT_GAP, _wrapped
from logos_engine.harness.spec import _gaps

from .toy_engine import (
    GIVE_UP_REPLIES,
    GOOD_REPLIES,
    PINNED_REPLIES,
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


async def test_the_prelude_runs_once_across_reruns():
    ctx = ToyCtx(GOOD_REPLIES)
    journal = Journal(ctx, HarnessState(), persist=False)
    for _ in range(2):
        ws = Workspace(ctx, journal)
        await work(ctx, TOY_SPEC_PRELUDE_ONLY, ws, _pipeline(ctx, ws), journal)
    assert ws.history("greeting") == [1]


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


async def test_a_queued_action_runs_the_agents_part_and_leaves_the_question_in_the_inbox():
    def agents_part(ctx, args):
        ws.put("agent_pick", {"ids": args.ids}, Actor.agent)
        return {"held_for_you": args.ids}

    ctx = ToyCtx(PINNED_REPLIES)
    ws = Workspace(ctx)
    tools = [
        replace(ht, when_queued=agents_part) if ht.action == "toy.select_set" else ht
        for ht in TOY_WITH_PINNED.tools
    ]
    pipeline = _pipeline(ctx, ws, Preset.milestones, Presence.away)
    await work(ctx, replace(TOY_WITH_PINNED, tools=tools), ws, pipeline)
    assert ws.get("selection") is None  # the call itself waits for the researcher
    assert ws.get("agent_pick") == {"ids": ["a"]}
    assert pipeline.inbox()[0].kind is InboxKind.question
    replies = [m["content"] for sent, _ in ctx.llm.sent for m in sent if m.get("role") == "tool"]
    assert any('"outcome": "queued"' in r and '"held_for_you": ["a"]' in r for r in replies)


async def test_an_exhausted_run_budget_stops_the_loop():
    ctx = ToyCtx(GOOD_REPLIES, budget=0)
    ws = Workspace(ctx)
    status = await work(ctx, TOY, ws, _pipeline(ctx, ws))
    assert status["greeting"].state is ItemState.red and ctx.llm_calls == 0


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


def test_several_entries_of_an_object_read_in_one_call_through_its_agent_view(toy_ctx):
    from logos_engine.harness.loop import _builtins, _ReadArgs

    def shown(ws, value):
        return [{**row, "hidden": None} for row in value]

    spec = replace(TOY, agent_views={"cards": shown})
    ws = Workspace(toy_ctx)
    ws.put("cards", [{"card_id": "c1", "hidden": 7}, {"card_id": "c2", "hidden": 8}], Actor.code)
    read = next(t for t in _builtins(spec, ws, []) if t.name == "read_object")
    got = read.run(toy_ctx, _ReadArgs(name="cards", keys=["c1", "c2", "c3"]))["entries"]
    assert '"hidden": null' in got["c1"]["value"] and '"card_id": "c2"' in got["c2"]["value"]
    assert "7" not in got["c1"]["value"] and "error" in got["c3"]  # the view holds; a miss is named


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


def test_with_views_only_the_researchers_requests_stay_readable(toy_ctx):
    """An agent asked to close the researcher's requests reads their words, whatever views the
    stage lists, and not the record ids code keeps beside them."""
    from logos_engine.harness import requests
    from logos_engine.harness.loop import _builtins, _ReadArgs

    views = {"greeting": lambda ws, value: {"text": "shown"}}
    spec = replace(TOY, agent_views=views, views_only=True)
    ws = Workspace(toy_ctx)
    ws.put("greeting", {"text": "Hello"}, Actor.code)
    requests.add(ws, ["Adjust the main test for the enrolment columns."], "toy")
    read = next(t for t in _builtins(spec, ws, []) if t.name == "read_object")
    shown = read.run(toy_ctx, _ReadArgs(name=requests.REQUESTS))
    assert "Adjust the main test for the enrolment columns." in shown["value"]
    assert "baseline" not in shown["value"]
    # a hidden object stays hidden, the requests included
    closed = replace(spec, hidden=frozenset({requests.REQUESTS}))
    hidden_read = next(t for t in _builtins(closed, ws, []) if t.name == "read_object")
    assert "value" not in hidden_read.run(toy_ctx, _ReadArgs(name=requests.REQUESTS))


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
