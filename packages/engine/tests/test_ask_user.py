"""``ctx.ask`` and the ``ask_user`` agent tool: a question gate inside a running step."""

import asyncio
import json

import pytest
from logos_contract import Phase
from pydantic import BaseModel

from logos_engine import (
    AskLimitReached,
    AskOption,
    EngineSpec,
    Finish,
    Step,
    StepResult,
    run_agent,
    runner,
)
from logos_engine.provider import ProviderUnavailable
from logos_engine.runner import PROVIDER_WAITS
from logos_engine.testing import EngineHarness, tool_reply
from logos_engine.testing.backoff import Backoff
from logos_engine.testing.harness import keys

OPTS = [AskOption(id="a", label="Zero"), AskOption(id="b", label="Missing")]
ASK = (
    "ask_user",
    {
        "question": "Is a blank WorkExp zero?",
        "options": [{"id": "a", "label": "Zero"}, {"id": "b", "label": "Missing"}],
        "recommended": "a",
        "why": "the label says: if 0, leave blank",
    },
)
DONE = tool_reply(("finish", {"note": "ok"}))


class Out(BaseModel):
    note: str = ""


FINISH = Finish(Out, lambda out, trace: [])


class Script:
    """A tool-calling client factory whose replies and call log are shared by every client, so
    they survive a pause (the resumed run builds a new client)."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.sent: list[list[dict]] = []

    def __call__(self, role, config, usage, settings=None):
        return self

    def complete(self, messages, tools):
        self.sent.append(json.loads(json.dumps(messages)))
        return self.replies[min(len(self.sent), len(self.replies)) - 1]


def spec(run) -> EngineSpec:
    return EngineSpec(
        engine_key="ask",
        version="1",
        steps=[Step("s0", "S0", Phase.drafting, run)],
        primary_artifact="out.md",
        output_schemas={"out.md": "ask.out/v1"},
        activity_types=["ask.assumption", "ask.ask_user", "ask.ask_user_answered"],
    )


async def agent_step(ctx) -> StepResult:
    result = await run_agent(
        ctx, "asker", role="stage", system="s", task="t", tools=[], finish=FINISH, ask_user=True
    )
    asks = [c.result_summary for c in result.trace.calls if c.tool == "ask_user"]
    return StepResult(outputs={"out.md": json.dumps({"stopped": result.stopped, "asks": asks})})


def output(h) -> dict | list:
    ((_, body),) = [(m, b) for m, b in h.platform.artifacts.values() if m.primary]
    return json.loads(body)


async def next_gate(h, run_id, previous=None):
    pause = Backoff()
    async with asyncio.timeout(5):
        while True:
            gate = (await h.state(run_id))["open_gate"]
            if gate and gate["gate_id"] != previous:
                return gate
            await pause()


async def finished(h, run_id):
    await h.wait_phase(run_id, "published")
    await h.wait_delivered(run_id)


def tool_texts(messages) -> list[str]:
    return [m["content"] for m in messages if m["role"] == "tool"]


async def test_light_ask_opens_a_question_gate_and_returns_the_answer(tmp_path):
    script = Script(tool_reply(ASK), DONE)
    async with EngineHarness(spec(agent_step), tmp_path / "runs", client_factory=script) as h:
        run_id = await h.create("light")
        gate = await next_gate(h, run_id)
        assert gate["kind"] == "question" and gate["step_key"] == "s0"
        assert gate["gate_id"] == "ask_user-1" and gate["default_option_id"] == "a"
        assert [o["option_id"] for o in gate["options"]] == ["a", "b", "other"]
        assert (
            "Is a blank WorkExp zero?" in gate["prompt"] and "if 0, leave blank" in gate["prompt"]
        )
        assert (await h.state(run_id))["phase"] == "awaiting_researcher"
        sent = await h.answer(run_id, gate["gate_id"], action="answer", option_id="b")
        assert sent.status_code == 200
        await finished(h, run_id)
        answer = json.loads(output(h)["asks"][0])
        assert (answer["option_id"], answer["label"], answer["by"]) == (
            "b",
            "Missing",
            "researcher",
        )
        assert answer["text"] == ""
        types = h.platform.types()
        assert types.count("run.gate_opened") == 1 and types.count("run.gate_closed") == 1
        assert types.count("ask.ask_user") == 1 and types.count("ask.ask_user_answered") == 1
        assert h.platform.of_type("ask.ask_user_answered")[0].payload["by"] == "researcher"
        assert (await h.state(run_id))["open_gate"] is None
    assert len(script.sent) == 2


async def test_an_answer_sent_by_the_system_is_not_the_researchers(tmp_path):
    script = Script(tool_reply(ASK), DONE)
    async with EngineHarness(spec(agent_step), tmp_path / "runs", client_factory=script) as h:
        run_id = await h.create("light")
        gate = await next_gate(h, run_id)
        sent = await h.answer(
            run_id, gate["gate_id"], action="answer", option_id="b", actor="system"
        )
        assert sent.status_code == 200
        await finished(h, run_id)
        assert json.loads(output(h)["asks"][0])["by"] == "agent"
        assert h.platform.of_type("ask.ask_user_answered")[0].payload["by"] == "agent"


async def test_other_returns_the_typed_text(tmp_path):
    script = Script(tool_reply(ASK), DONE)
    async with EngineHarness(spec(agent_step), tmp_path / "runs", client_factory=script) as h:
        run_id = await h.create("light")
        gate = await next_gate(h, run_id)
        await h.answer(
            run_id, gate["gate_id"], action="answer", option_id="other", text="zero years"
        )
        await finished(h, run_id)
    (given,) = [json.loads(t) for t in tool_texts(script.sent[1])]
    assert given["option_id"] == "other" and given["text"] == "zero years"
    assert given["by"] == "researcher"


async def test_auto_applies_recommended_and_records_an_assumption(tmp_path):
    script = Script(tool_reply(ASK), DONE)
    async with EngineHarness(spec(agent_step), tmp_path / "runs", client_factory=script) as h:
        run_id = await h.create("auto")
        await finished(h, run_id)
        assert "run.gate_opened" not in h.platform.types()
        (assumed,) = h.platform.of_type("ask.assumption")
        assert assumed.payload["default"] == "Zero"
        assert h.platform.of_type("ask.ask_user_answered")[0].payload["by"] == "agent"
    (given,) = [json.loads(t) for t in tool_texts(script.sent[1])]
    assert (given["option_id"], given["by"]) == ("a", "agent")


async def test_fourth_ask_in_a_step_is_refused(tmp_path):
    async def run(ctx):
        got = []
        for i in range(4):
            try:
                got.append((await ctx.ask_async(f"Q{i}", OPTS, "a", "w")).option_id)
            except AskLimitReached:
                got.append("limit")
        return StepResult(outputs={"out.md": json.dumps(got)})

    async with EngineHarness(spec(run), tmp_path / "runs") as h:
        run_id = await h.create("light")
        previous = None
        for _ in range(3):
            gate = await next_gate(h, run_id, previous)
            previous = gate["gate_id"]
            await h.answer(run_id, previous, action="answer", option_id="b")
        await finished(h, run_id)
        assert output(h) == ["b", "b", "b", "limit"]
        assert h.platform.types().count("run.gate_opened") == 3


async def test_the_ask_limit_is_a_setting_of_the_run(tmp_path):
    async def run(ctx):
        got = []
        for i in range(3):
            try:
                got.append((await ctx.ask_async(f"Q{i}", OPTS, "a", "w")).option_id)
            except AskLimitReached:
                got.append("limit")
        return StepResult(outputs={"out.md": json.dumps(got)})

    async with EngineHarness(spec(run), tmp_path / "runs", settings={"ask_limit": 1}) as h:
        run_id = await h.create("light")
        gate = await next_gate(h, run_id)
        await h.answer(run_id, gate["gate_id"], action="answer", option_id="b")
        await finished(h, run_id)
        assert output(h) == ["b", "limit", "limit"]


async def test_a_permission_ask_is_not_limited_and_does_not_spend_the_limit(tmp_path):
    async def run(ctx):
        got = []
        for i in range(4):
            got.append((await ctx.ask_async(f"P{i}", OPTS, "a", "w", counted=False)).option_id)
        for i in range(4):
            try:
                got.append((await ctx.ask_async(f"Q{i}", OPTS, "a", "w")).option_id)
            except AskLimitReached:
                got.append("limit")
        return StepResult(outputs={"out.md": json.dumps(got)})

    async with EngineHarness(spec(run), tmp_path / "runs") as h:
        run_id = await h.create("light")
        previous = None
        for _ in range(7):
            gate = await next_gate(h, run_id, previous)
            previous = gate["gate_id"]
            await h.answer(run_id, previous, action="answer", option_id="b")
        await finished(h, run_id)
        assert output(h) == ["b"] * 7 + ["limit"]
        assert h.platform.types().count("run.gate_opened") == 7


async def test_bad_options_are_returned_to_the_agent(tmp_path):
    def ask(**changes):
        return ("ask_user", {**ASK[1], **changes})

    one = ask(options=[{"id": "a", "label": "Zero"}])
    four = ask(options=[{"id": s, "label": s} for s in "abcd"])
    unknown = ask(recommended="z")
    taken = ask(options=[{"id": "other", "label": "x"}, {"id": "b", "label": "y"}])
    script = Script(tool_reply(one, four, unknown, taken), DONE)
    async with EngineHarness(spec(agent_step), tmp_path / "runs", client_factory=script) as h:
        run_id = await h.create("light")
        await finished(h, run_id)  # no gate opens, so the agent reaches finish by itself
        assert "run.gate_opened" not in h.platform.types()
        assert output(h)["stopped"] == "finished"
    texts = tool_texts(script.sent[1])
    assert len(texts) == 4 and all("options" in t and "error" in t for t in texts)


def _phases(events, phase):
    return [e for e in events if e.get("phase") == phase and e["type"] == "run.phase_changed"]


async def test_pause_while_asking_resumes_without_a_new_model_call(tmp_path):
    script = Script(tool_reply(ASK), DONE)
    async with EngineHarness(spec(agent_step), tmp_path / "runs", client_factory=script) as h:
        run_id = await h.create("light")
        gate = await next_gate(h, run_id)
        assert (await h.pause(run_id)).status_code == 200
        await h.wait_phase(run_id, "paused")
        assert len(script.sent) == 1
        assert (await h.resume(run_id, keys())).status_code == 200
        pause = Backoff()
        async with asyncio.timeout(5):  # the step ran again and waits at the same gate
            while len(_phases(await h.events(run_id), "awaiting_researcher")) < 3:
                await pause()
        again = await next_gate(h, run_id)
        assert again["gate_id"] == gate["gate_id"] and len(script.sent) == 1
        await h.answer(run_id, gate["gate_id"], action="answer", option_id="b")
        await finished(h, run_id)
        assert h.platform.types().count("run.gate_opened") == 1
        assert h.platform.types().count("ask.ask_user") == 1
    assert len(script.sent) == 2  # only the call after the ask
    # the agent went on from its saved messages: the ask is in the history it was sent
    roles = [m["role"] for m in script.sent[1]]
    assert roles == ["system", "user", "assistant", "tool"]
    assert json.loads(tool_texts(script.sent[1])[0])["option_id"] == "b"
    assert not list((tmp_path / "runs").rglob("agent-*.json"))


async def test_answer_given_while_paused_is_used_on_resume(tmp_path):
    script = Script(tool_reply(ASK), DONE)
    async with EngineHarness(spec(agent_step), tmp_path / "runs", client_factory=script) as h:
        run_id = await h.create("light")
        gate = await next_gate(h, run_id)
        await h.pause(run_id)
        await h.wait_phase(run_id, "paused")
        assert (
            await h.answer(run_id, gate["gate_id"], action="answer", option_id="b")
        ).status_code == 200
        await h.resume(run_id, keys())
        await finished(h, run_id)
        assert h.platform.types().count("run.gate_opened") == 1
    assert len(script.sent) == 2


async def test_rerun_of_an_answered_step_returns_the_stored_answer(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "PROVIDER_WAITS", tuple(0 for _ in PROVIDER_WAITS))
    runs = []

    def run(ctx):  # a sync step: ctx.ask blocks its worker thread
        first = ctx.ask("Q1", OPTS, "a", "w")
        runs.append(1)
        if len(runs) == 1:
            raise ProviderUnavailable("down after the first answer")
        second = ctx.ask("Q2", OPTS, "a", "w")
        return StepResult(outputs={"out.md": json.dumps([first.option_id, second.option_id])})

    async with EngineHarness(spec(run), tmp_path / "runs") as h:
        run_id = await h.create("light")
        first = await next_gate(h, run_id)
        await h.answer(run_id, first["gate_id"], action="answer", option_id="b")
        await h.wait_phase(run_id, "paused")
        assert (await h.resume(run_id, keys())).status_code == 200
        second = await next_gate(h, run_id, first["gate_id"])
        assert "Q2" in second["prompt"] and second["gate_id"] == "ask_user-2"
        await h.answer(run_id, second["gate_id"], action="answer", option_id="a")
        await finished(h, run_id)
        assert output(h) == ["b", "a"]
        assert h.platform.types().count("run.gate_opened") == 2
    assert len(runs) == 2


@pytest.mark.parametrize(
    ("options", "recommended"),
    [(OPTS[:1], "a"), ([*OPTS, AskOption(id="c", label="C"), AskOption(id="d", label="D")], "a")]
    + [(OPTS, "z"), ([OPTS[0], OPTS[0]], "a"), ([OPTS[0], AskOption(id="other", label="x")], "a")],
)
async def test_ask_rejects_bad_options_before_any_gate(tmp_path, options, recommended):
    async def run(ctx):
        with pytest.raises(ValueError):
            await ctx.ask_async("Q", options, recommended, "w")
        return StepResult(outputs={"out.md": "[]"})

    async with EngineHarness(spec(run), tmp_path / "runs") as h:
        run_id = await h.create("light")
        await finished(h, run_id)
        assert "run.gate_opened" not in h.platform.types()


async def test_a_sealed_ask_keeps_the_recommendation_until_the_answer_is_stored(tmp_path):
    async def run(ctx):
        sealed = await ctx.ask_async("Sealed?", OPTS, "a", "w", sealed=True)
        open_ = await ctx.ask_async("Open?", OPTS, "a", "w")
        return StepResult(outputs={"out.md": json.dumps([sealed.option_id, open_.option_id])})

    async with EngineHarness(spec(run), tmp_path / "runs") as h:
        run_id = await h.create("light")
        gate = await next_gate(h, run_id)
        assert gate["default_option_id"] == "other"
        (asked,) = h.platform.of_type("ask.ask_user")
        assert "recommended" not in asked.payload and asked.payload["question"] == "Sealed?"
        assert h.platform.of_type("ask.ask_user_answered") == []
        await h.answer(run_id, gate["gate_id"], action="answer", option_id="b")
        gate = await next_gate(h, run_id, gate["gate_id"])
        # positive control: an unsealed ask shows its recommendation as before
        assert gate["default_option_id"] == "a"
        assert h.platform.of_type("ask.ask_user")[1].payload["recommended"] == "a"
        await h.answer(run_id, gate["gate_id"], action="answer", option_id="b")
        await finished(h, run_id)
        answered = h.platform.of_type("ask.ask_user_answered")
        assert answered[0].payload["recommended"] == "a"
        assert "recommended" not in answered[1].payload
        assert output(h) == ["b", "b"]


async def test_a_sealed_ask_in_auto_applies_the_recommendation(tmp_path):
    async def run(ctx):
        got = await ctx.ask_async("Sealed?", OPTS, "a", "w", sealed=True)
        return StepResult(outputs={"out.md": json.dumps([got.option_id, got.by])})

    async with EngineHarness(spec(run), tmp_path / "runs") as h:
        run_id = await h.create("auto")
        await finished(h, run_id)
        assert output(h) == ["a", "agent"]
