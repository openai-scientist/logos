"""``ctx.ask`` and the ``ask_user`` agent tool: a question gate inside a running step."""

import asyncio
import json
from dataclasses import replace

import pytest
from logos_contract import Gate, Phase
from pydantic import BaseModel

from logos_engine import (
    AskOption,
    EngineSpec,
    Finish,
    Step,
    StepResult,
    run_agent,
    runner,
)
from logos_engine.context import OptionFact
from logos_engine.harness.actions import FRAMED_OPTIONS
from logos_engine.harness.checkpoint import Checkpoint, render
from logos_engine.language import language_rule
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


def spec(run, rewrites_gates: bool = False) -> EngineSpec:
    return EngineSpec(
        rewrites_gates=rewrites_gates,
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


PLAN_DATA = {"records": [{"id": "adjustment_set:H1#1", "kind": "adjustment_set", "value": ["a"]}]}


async def data_step(ctx) -> StepResult:
    lock = await ctx.ask_async(
        "Lock the plan?",
        OPTS,
        "a",
        "it locks",
        counted=False,
        action="ask.commit",
        data=PLAN_DATA,
    )
    ordinary = await ctx.ask_async("Anything else?", OPTS, "a", "it asks", counted=False)
    return StepResult(outputs={"out.md": json.dumps({"lock": lock.by, "ordinary": ordinary.by})})


@pytest.mark.parametrize("mode", ["light", "auto"])
async def test_question_data_and_authority_follow_the_action(tmp_path, mode):
    engine = replace(spec(data_step), researcher_decisions=frozenset({"ask.commit"}))
    async with EngineHarness(engine, tmp_path / "runs") as h:
        run_id = await h.create(mode)
        first = await next_gate(h, run_id)
        assert first["data"] == PLAN_DATA
        assert (await h.state(run_id))["phase"] == "awaiting_researcher"
        rejected = await h.answer(
            run_id, first["gate_id"], action="answer", option_id="a", actor="system"
        )
        assert rejected.status_code == 422
        await h.answer(run_id, first["gate_id"], action="answer", option_id="a")
        if mode == "auto":
            await finished(h, run_id)
            assert output(h) == {"lock": "researcher", "ordinary": "agent"}
            (recorded,) = h.platform.of_type("ask.ask_user_answered")
            assert recorded.payload["by"] == "researcher"
            assert len(h.platform.of_type("ask.assumption")) == 1
            return
        second = await next_gate(h, run_id, first["gate_id"])
        assert "data" not in second
        await h.answer(run_id, second["gate_id"], action="answer", option_id="a")
        # the reply to the first answer was lost: sent again after a later gate, it is a success
        late = await h.answer(run_id, first["gate_id"], action="answer", option_id="a")
        assert late.status_code == 200
        await finished(h, run_id)
        opened = [e.payload for e in h.platform.of_type("run.gate_opened")]
        assert [p.get("data") for p in opened] == [PLAN_DATA, None]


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


DROP_FACTS = [OptionFact(name="rows left", value=334, unit="rows", ref="column:exam_score")]
DROP = [
    AskOption(
        id="drop",
        label="Drop them",
        description="The 12 rows leave the table.",
        facts=DROP_FACTS,
        source_refs=["card:missing-scores"],
        strategy="complete cases",
    ),
    AskOption(id="keep", label="Keep them", description="The rows stay as blanks."),
]


async def vi_step(ctx) -> StepResult:
    answer = await ctx.ask_async(
        "Of 346 rows, 12 have no exam score. Drop them?", DROP, "drop", "it changes n",
        counted=False, header="Blanks",
    )  # fmt: skip
    return StepResult(outputs={"out.md": json.dumps(answer.model_dump())})


def _vi(score: str) -> dict:
    return {
        "header": "Ô trống",
        "question": f"Trong 346 dòng có {score} dòng thiếu điểm thi. Bỏ các dòng đó?",
        "why": "Việc này đổi cỡ mẫu.",
        "options": [
            {"id": "drop", "label": "Bỏ các dòng", "description": "12 dòng bị bỏ khỏi bảng."},
            {"id": "keep", "label": "Giữ lại", "description": "Các dòng giữ nguyên là ô trống."},
        ],
    }


async def test_a_vietnamese_question_is_shown_only_when_it_keeps_every_number(tmp_path):
    """S1 at the gate: the rewrite that keeps 346 and 12 is what the researcher reads; the one that
    turns 12 into 21 is never shown, and the gate falls back to the words of code. In every case
    the facts, sources and strategy of an option reach the Platform's gate as code wrote them."""
    for language, score, kept in (("vi", "12", True), ("vi", "21", False), ("en", "12", False)):
        script = Script(tool_reply(("finish", _vi(score))))
        runs = tmp_path / f"{language}-{score}"
        async with EngineHarness(spec(vi_step, True), runs, client_factory=script) as h:
            run_id = await h.create("light", language=language)
            gate = await next_gate(h, run_id)
            words = [gate["prompt"], gate["header"]]
            words += [f"{o['label']} {o['description']}" for o in gate["options"]]
            assert ("Trong 346 dòng" in gate["prompt"]) is kept
            assert not any("21" in w for w in words)
            assert [o["option_id"] for o in gate["options"]] == ["drop", "keep", "other"]
            # the header has no number: it is judged on its own, apart from the question
            assert gate["header"] == ("Ô trống" if language == "vi" else "Blanks")
            (opened,) = h.platform.of_type("run.gate_opened")
            drop, keep, _ = Gate.model_validate(opened.payload).options
            assert [f.model_dump() for f in drop.facts] == [f.model_dump() for f in DROP_FACTS]
            assert (drop.source_refs, drop.strategy) == (["card:missing-scores"], "complete cases")
            assert (keep.facts, keep.source_refs, keep.strategy) == ([], [], "")
            # the model that writes the question is told the run's language by the shared agent path
            told = json.dumps(language_rule("vi"))[1:-1] in json.dumps(script.sent)
            assert told is (language == "vi")
            if kept:  # the facts never went to the model
                assert "334" not in json.dumps(script.sent)
            await h.answer(run_id, gate["gate_id"], action="answer", option_id="keep")
            await finished(h, run_id)
            assert output(h)["option_id"] == "keep"  # bound to the id, not to the words


async def test_a_stage_that_does_not_rewrite_makes_no_model_call_for_its_gate(tmp_path):
    """The question of a stage that writes its own gates reaches the gate with its words and
    option ids as they are, in a Vietnamese run, and no model call is made for it; the same stage
    with the rewrite switched on does make the call (positive control)."""
    for rewrites, calls in ((False, 0), (True, 1)):
        script = Script(tool_reply(("finish", _vi("12"))))
        async with EngineHarness(
            spec(vi_step, rewrites), tmp_path / str(rewrites), client_factory=script
        ) as h:
            run_id = await h.create("light", language="vi")
            gate = await next_gate(h, run_id)
            assert len(script.sent) == calls
            assert [o["option_id"] for o in gate["options"]] == ["drop", "keep", "other"]
            assert ("Trong 346 dòng" in gate["prompt"]) is rewrites
            await h.answer(run_id, gate["gate_id"], action="answer", option_id="keep")
            await finished(h, run_id)


async def test_one_line_that_changes_a_number_keeps_the_source_and_the_others_are_shown(tmp_path):
    """S1 line by line: the option whose description turns 12 into 21 shows its source words, the
    question and the other option stay translated, and the header over the limit is cut."""
    reply = _vi("12")
    reply["options"][0]["description"] = "21 dòng bị bỏ khỏi bảng."
    reply["header"] = "Các ô trống của điểm thi"
    script = Script(tool_reply(("finish", reply)))
    async with EngineHarness(spec(vi_step, True), tmp_path, client_factory=script) as h:
        run_id = await h.create("light", language="vi")
        gate = await next_gate(h, run_id)
        drop, keep, _ = gate["options"]
        assert "Trong 346 dòng" in gate["prompt"]
        assert (drop["label"], drop["description"]) == (
            "Bỏ các dòng",
            "The 12 rows leave the table.",
        )
        assert keep["label"] == "Giữ lại"
        assert gate["header"] == "Các ô trống"
        await h.answer(run_id, gate["gate_id"], action="answer", option_id="keep")
        await finished(h, run_id)


# Gate 004 of the student-journey run 2c: the question whose whole rewrite never passed.
DECIDES = (
    "Confirm how your data was collected: how it was measured, its design, how the sample was "
    "drawn, which larger group it comes from and whether it represents that group."
)
DATA_BLOCK = [
    "Collected by, per group of columns:",
    "  G1, G2, G3: records kept for another purpose (administrative data).",
    "Sample: the people who were within reach.",
    "Larger group: students of Portuguese at two public schools in 2005-2006.",
]
FRAMED = render(
    Checkpoint(
        decides=DECIDES,
        why="An assistant read these from the data and cannot know them.",
        if_approved="The statements are marked as confirmed by you.",
        risk="A wrong answer puts a false statement about the origin of the data on the card.",
    ),
    "\n".join(DATA_BLOCK),
)


async def framed_step(ctx) -> StepResult:
    answer = await ctx.ask_async(
        FRAMED, FRAMED_OPTIONS, "approve", "The agent did this work on its own.",
        counted=False, header="Source",
    )  # fmt: skip
    return StepResult(outputs={"out.md": json.dumps(answer.model_dump())})


class Routed(Script):
    """A script that answers each declared call by the fields its answer must have."""

    def __init__(self, replies: dict[str, dict]):
        super().__init__()
        self.by_field = replies

    def complete(self, messages, tools):
        self.sent.append(json.loads(json.dumps(messages)))
        field = '"lines"' if '"lines"' in json.dumps(tools, default=str) else '"question"'
        return tool_reply(("finish", self.by_field[field]))


def _frame_said() -> dict:
    return {
        "header": "Nguồn",
        "why": "Agent đã tự làm việc này.",
        "lines": [
            "Xác nhận dữ liệu của bạn được thu thập thế nào: đo ra sao, thiết kế, cách chọn mẫu.",
            "Thu thập bởi, theo từng nhóm cột:",
        ],
        "options": [
            {"id": "approve", "label": "Đồng ý (khuyến nghị)", "description": "Agent làm tiếp."},
            {"id": "reject", "label": "Từ chối", "description": "Không có gì được chạy."},
        ],
    }


async def test_a_framed_question_whose_rewrite_fails_still_has_its_frame_translated(tmp_path):
    """The whole rewrite is rejected (it changes 2005-2006), so the second call translates the
    sentences of the frame only: the decision line is no longer the English source, the data block
    is the lines code wrote. In English nothing is translated."""
    said = _frame_said()
    rewrite = {**said, "question": FRAMED.replace("2005-2006", "2005-2007")}
    del rewrite["lines"]
    for language in ("vi", "en"):
        script = Routed({'"question"': rewrite, '"lines"': said})
        runs = tmp_path / language
        async with EngineHarness(spec(framed_step, True), runs, client_factory=script) as h:
            run_id = await h.create("light", language=language)
            gate = await next_gate(h, run_id)
            lines = gate["prompt"].split("\n")
            decision = next(x for x in lines if x.startswith(("Quyết định: ", "Decision: ")))
            assert (decision.partition(": ")[2] == DECIDES) is (language == "en")
            assert all(row in lines for row in DATA_BLOCK[1:])  # the data block is code's
            assert [o["option_id"] for o in gate["options"]] == ["approve", "reject", "other"]
            assert gate["header"] == ("Nguồn" if language == "vi" else "Source")
            await h.answer(run_id, gate["gate_id"], action="answer", option_id="approve")
            await finished(h, run_id)
