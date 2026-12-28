"""The phase heads the instructions and the Skill index and changes between two model calls of one
turn; a tool of another phase is refused with why, and every call records the phase. The
reasoning effort is sent only
when set, for the assistant and the critic apart, and the usage event names it. On the Responses
API the encrypted reasoning comes back and is sent again; an endpoint without it is refused at
once."""

from __future__ import annotations

import json

import httpx
import pytest
from agents import OpenAIChatCompletionsModel, OpenAIResponsesModel
from agents.testing import ScriptedModel, assistant_message, function_call

from logos_agent import (
    AgentConfig,
    CellDisclosure,
    ConfigError,
    MemoryRecord,
    PhaseNow,
    Runtime,
    Skill,
    StaticSkills,
    build_model,
    ensure_api,
    index_text,
    parse_skill,
    skill_sha256,
    tool,
)

ENV = {
    "LOGOS_AGENT_BASE_URL": "http://router.test/v1",
    "LOGOS_AGENT_API_KEY": "sk-x",
    "LOGOS_AGENT_MODEL": "router-model",
    "LOGOS_AGENT_CRITIC_MODEL": "critic-model",
}


@tool(reads_outcome=False, changes_data=False, decision=False, words={"count"})
def count_rows(group: str) -> dict:
    """Count the rows of a group."""
    return {"count": {"n": 50}}


def make(model, tools, record, **more) -> Runtime:
    return Runtime(
        model=model,
        tools=tools,
        instructions="You are a research assistant.",
        record=record,
        disclosure=CellDisclosure(),
        **more,
    )


# ---- the phase ----------------------------------------------------------------------------------


class Seen(ScriptedModel):
    """A scripted model that keeps the instructions of each call."""

    def __init__(self, turns) -> None:
        super().__init__(turns)
        self.instructions: list[str] = []

    async def get_response(self, system_instructions, *args, **kwargs):
        self.instructions.append(system_instructions or "")
        return await super().get_response(system_instructions, *args, **kwargs)

    def stream_response(self, system_instructions, *args, **kwargs):
        self.instructions.append(system_instructions or "")
        return super().stream_response(system_instructions, *args, **kwargs)


SKILLS = StaticSkills(
    [
        Skill(name="alpha-general", description="Any time."),
        Skill(name="zeta-survey", description="When surveying.", phases=("survey",)),
    ]
)


async def test_the_phase_heads_the_instructions_and_changes_within_a_turn():
    now = {"phase": PhaseNow("understand", "## Current phase\n\nUnderstand the columns.")}

    @tool(reads_outcome=False, changes_data=False, decision=False, words={"moved"})
    def move_on(to: str) -> dict:
        """Move to another phase."""
        now["phase"] = PhaseNow(to, f"## Current phase\n\nNow {to}.")
        return {"moved": {"n": 1}}

    model = Seen(
        [
            [function_call("move_on", {"to": "survey"}, call_id="m1")],
            [function_call("count_rows", {"group": "a"}, call_id="c1")],
            [assistant_message("Done.")],
        ]
    )
    record = MemoryRecord()
    runtime = make(model, [move_on, count_rows], record, skills=SKILLS, phase=lambda: now["phase"])
    out = await runtime.run("go")
    assert out.output == "Done."

    first, second, _ = model.instructions
    assert "Understand the columns." in first and "Now survey." not in first
    assert "Now survey." in second and "Understand the columns." not in second
    # the Skills of the phase head the index once the phase is theirs
    assert first.index("alpha-general") < first.index("zeta-survey")
    assert second.index("zeta-survey") < second.index("alpha-general")
    assert "zeta-survey: When surveying. (current phase)" in second
    # a tool no phase refuses runs, and records the phase it was called in
    started = {e["tool"]: e["phase"] for e in record.of_type("tool.started")}
    assert started == {"move_on": "understand", "count_rows": "survey"}
    assert {e["status"] for e in record.of_type("tool.finished")} == {"ran"}


async def test_the_skills_of_the_phase_come_whole_in_the_instructions_read_once():
    skills = StaticSkills(
        [
            Skill(name="alpha-general", description="Any time.", text="General rule."),
            Skill(name="zeta-survey", description="d", text="Survey rule.", phases=("survey",)),
        ]
    )
    phase = PhaseNow("survey", "## Current phase")
    model = Seen(
        [[function_call("count_rows", {"group": "a"}, call_id="c1")], [assistant_message("ok")]]
    )
    await make(model, [count_rows], MemoryRecord(), skills=skills, phase=lambda: phase).run("go")
    first, second = model.instructions
    assert "Survey rule." in first and first == second  # the same text at each call
    assert "General rule." not in first  # a Skill of no phase is read on demand
    assert [r["name"] for r in skills.reads] == ["zeta-survey"]  # read once, and recorded


async def test_a_tool_of_another_phase_is_refused_with_the_phase_it_belongs_to():
    why = "refused: count_rows does the work of Survey; the study is in Understand."
    model = Seen(
        [
            [function_call("count_rows", {"group": "a"}, call_id="c1")],
            [assistant_message("It belongs to the survey.")],
        ]
    )
    record = MemoryRecord()
    phase = PhaseNow("understand", "## Current phase", {"count_rows": why})
    await make(model, [count_rows], record, phase=lambda: phase).run("count")
    (finished,) = record.of_type("tool.finished")
    assert (finished["status"], finished["reason"]) == ("refused", "other_phase")


def test_a_skill_names_its_phases_and_the_index_puts_them_first():
    raw = "---\nname: a\ndescription: d\nstages: data\nphases: [understand, diagnose]\n---\nBody"
    skill = parse_skill(raw)
    assert skill.phases == ("diagnose", "understand")
    assert skill.sha256 == skill_sha256("a", "d", ["data"], "Body", ["understand", "diagnose"])
    # a Skill without phases keeps the hash it had before phases existed
    plain = parse_skill("---\nname: a\ndescription: d\nstages: data\n---\nBody")
    assert plain.phases == () and plain.sha256 == skill_sha256("a", "d", ["data"], "Body")
    text = index_text(SKILLS.index(), "survey")
    assert text.index("zeta-survey") < text.index("alpha-general")
    assert index_text(SKILLS.index()) == index_text(SKILLS.index(), None)


# ---- the model settings -------------------------------------------------------------------------


def chunks(message: dict) -> bytes:
    base = {"id": "chatcmpl-1", "created": 0, "model": "router-model"}
    base["object"] = "chat.completion.chunk"
    frames = [
        {**base, "choices": [{"index": 0, "delta": {"role": "assistant", **message},
                              "finish_reason": None}]},
        {**base, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
        {**base, "choices": [], "usage": {"prompt_tokens": 3, "completion_tokens": 2,
                                          "total_tokens": 5}},
    ]  # fmt: skip
    return ("".join(f"data: {json.dumps(f)}\n\n" for f in frames) + "data: [DONE]\n\n").encode()


async def _chat_request(config: AgentConfig) -> tuple[dict, MemoryRecord]:
    sent: list[dict] = []

    def router(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content))
        return httpx.Response(
            200, content=chunks({"content": "Hi."}), headers={"content-type": "text/event-stream"}
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(router))
    model = build_model(config, http_client=client)
    assert isinstance(model, OpenAIChatCompletionsModel)
    record = MemoryRecord()
    await make(model, [count_rows], record, model_settings=config.model_settings()).run("hi")
    (body,) = sent
    return body, record


@pytest.mark.parametrize(
    ("env", "assistant", "critic"),
    [
        ({}, "medium", "medium"),  # unset, medium is sent: no effort named thinks longest
        (
            {"LOGOS_AGENT_REASONING_EFFORT": "low", "LOGOS_CRITIC_REASONING_EFFORT": "high"},
            "low",
            "high",
        ),
    ],
)
async def test_each_role_sends_its_effort_and_medium_when_none_is_set(env, assistant, critic):
    config = AgentConfig.from_env({**ENV, **env})
    for role_config, effort in ((config, assistant), (config.critic(), critic)):
        body, record = await _chat_request(role_config)
        assert body["model"] == role_config.model
        assert body["reasoning_effort"] == effort
        (usage,) = record.of_type("usage")
        assert usage["reasoning_effort"] == effort


def test_an_unknown_effort_or_api_is_refused():
    with pytest.raises(ConfigError, match="LOGOS_AGENT_REASONING_EFFORT=hard"):
        AgentConfig.from_env({**ENV, "LOGOS_AGENT_REASONING_EFFORT": "hard"})
    with pytest.raises(ConfigError, match="LOGOS_AGENT_API=grpc"):
        AgentConfig.from_env({**ENV, "LOGOS_AGENT_API": "grpc"})
    assert AgentConfig.from_env(ENV).api == "chat"
    # several tool calls in one step are always allowed; unset, the effort is medium
    plain = AgentConfig.from_env(ENV).model_settings()
    assert plain.parallel_tool_calls is True and plain.reasoning.effort == "medium"


# ---- the Responses API --------------------------------------------------------------------------


def _response(output: list[dict]) -> dict:
    return {
        "id": "resp_1",
        "object": "response",
        "created_at": 0,
        "model": "router-model",
        "status": "completed",
        "output": output,
        "parallel_tool_calls": True,
        "tool_choice": "auto",
        "tools": [],
        "usage": {
            "input_tokens": 5,
            "output_tokens": 3,
            "total_tokens": 8,
            "input_tokens_details": {"cached_tokens": 0},
            "output_tokens_details": {"reasoning_tokens": 2},
        },
    }


def _stream(output: list[dict]) -> bytes:
    done = {"type": "response.completed", "sequence_number": 1, "response": _response(output)}
    return f"event: response.completed\ndata: {json.dumps(done)}\n\n".encode()


REASONED = [
    {"type": "reasoning", "id": "rs_1", "summary": [], "encrypted_content": "ENCRYPTED-1"},
    {
        "type": "function_call",
        "id": "fc_1",
        "call_id": "c1",
        "name": "count_rows",
        "arguments": json.dumps({"group": "a"}),
        "status": "completed",
    },
]
ANSWER = [
    {
        "type": "message",
        "id": "msg_1",
        "role": "assistant",
        "status": "completed",
        "content": [{"type": "output_text", "text": "There are 50.", "annotations": []}],
    }
]


async def test_the_responses_api_sends_the_encrypted_reasoning_again():
    config = AgentConfig.from_env(
        {**ENV, "LOGOS_AGENT_API": "responses", "LOGOS_AGENT_REASONING_EFFORT": "medium"}
    )
    sent: list[dict] = []
    replies = iter([_stream(REASONED), _stream(ANSWER)])

    def router(request: httpx.Request) -> httpx.Response:
        assert request.url.path.endswith("/responses")
        sent.append(json.loads(request.content))
        return httpx.Response(
            200, content=next(replies), headers={"content-type": "text/event-stream"}
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(router))
    model = build_model(config, http_client=client)
    assert isinstance(model, OpenAIResponsesModel)
    record = MemoryRecord()
    out = await make(model, [count_rows], record, model_settings=config.model_settings()).run("n?")
    assert out.output == "There are 50."

    first, second = sent
    for body in sent:
        assert body["store"] is False
        assert body["include"] == ["reasoning.encrypted_content"]
        assert body["reasoning"] == {"effort": "medium"}
    again = [i for i in second["input"] if i.get("type") == "reasoning"]
    assert [i["encrypted_content"] for i in again] == ["ENCRYPTED-1"]
    assert not [i for i in first["input"] if i.get("type") == "reasoning"]
    (usage,) = record.of_type("usage")
    assert usage["reasoning_effort"] == "medium"


async def test_an_endpoint_without_the_responses_api_is_refused_at_once():
    config = AgentConfig.from_env({**ENV, "LOGOS_AGENT_API": "responses"})
    calls: list[str] = []

    def router(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.path)
        return httpx.Response(404, json={"error": {"message": "not found"}})

    client = httpx.AsyncClient(transport=httpx.MockTransport(router))
    with pytest.raises(ConfigError, match=r"does not serve the Responses API.*HTTP 404"):
        await ensure_api(config, http_client=client)
    assert calls == ["/v1/responses"]  # once, never retried, never sent to chat instead

    served = AgentConfig.from_env(
        {**ENV, "LOGOS_AGENT_API": "responses", "LOGOS_AGENT_MODEL": "served-model"}
    )

    def ok(request: httpx.Request) -> httpx.Response:
        calls.append("ok")
        return httpx.Response(200, json=_response(ANSWER))

    client = httpx.AsyncClient(transport=httpx.MockTransport(ok))
    await ensure_api(served, http_client=client)
    await ensure_api(served, http_client=client)  # checked once per process
    assert calls.count("ok") == 1
    # chat is never checked
    await ensure_api(AgentConfig.from_env(ENV), http_client=client)
    assert calls.count("ok") == 1


def test_old_tool_results_are_sent_as_a_line_and_the_recent_ones_whole():
    """A long turn does not send every result it ever read at each model call: the last
    ``KEPT_RESULTS`` go whole, older long ones become a line naming the tool ``TRIM_STEP`` at a
    time, and what the researcher answered is never shortened."""
    from logos_agent.runtime import KEPT_RESULTS, TRIM_ABOVE, TRIM_STEP, trimmed

    long = "x" * (TRIM_ABOVE + 1)
    items: list = [{"role": "user", "content": "go"}]
    for n in range(KEPT_RESULTS + TRIM_STEP + 2):
        name = "ask_researcher" if n == 1 else "data_columns"
        items.append({"type": "function_call", "call_id": f"c{n}", "name": name,
                      "arguments": '{"levels": 3}'})  # fmt: skip
        items.append({"type": "function_call_output", "call_id": f"c{n}", "output": long})
    items.append({"type": "function_call_output", "call_id": "c0", "output": "short"})
    out = trimmed(items)
    outputs = [i["output"] for i in out if i.get("type") == "function_call_output"]
    assert outputs[0].startswith('[an earlier result of data_columns({"levels": 3})')
    assert outputs[1] == long  # the researcher's answer stays whole
    assert all(o.startswith("[an earlier result") for o in outputs[2:TRIM_STEP])
    assert outputs[TRIM_STEP:-1] == [long] * (KEPT_RESULTS + 2)  # the next ones wait for a step
    # one more result does not shorten one more: what was sent before is sent again as it was
    later = trimmed([*items, {"type": "function_call_output", "call_id": "c1", "output": long}])
    assert later[: len(out)] == out
    assert outputs[-1] == "short"
    assert out[0] == items[0] and len(out) == len(items)
    assert items[2]["output"] == long  # the input itself is left as it was


def test_an_input_too_long_for_the_model_loses_its_oldest_long_results_first():
    """One long output made this turn and every later one fail: the model refused the input."""
    from logos_agent.runtime import INPUT_MAX, fitted

    def result(n, size):
        return {"type": "function_call_output", "call_id": f"c{n}", "output": "x" * size}

    words = {"role": "user", "content": "w" * 50_000}
    items = [words, result(0, 310_000), result(1, 900), result(2, 300_000), result(3, 300_000)]
    assert fitted(items[:4]) == items[:4]
    out = fitted(items)
    assert "[cut here: 310000 characters in all" in out[1]["output"]
    assert out[0] == words and out[2:] == items[2:]
    newest = [words, result(0, 5_000), result(1, INPUT_MAX)]
    assert fitted(newest)[2] == newest[2]  # the model has not read it yet


def test_the_work_of_a_phase_left_is_not_sent_again():
    from logos_agent.runtime import PHASE_LEFT, folded

    def call(n, name, output):
        return [{"type": "function_call", "call_id": n, "name": name, "arguments": "{}"},
                {"type": "function_call_output", "call_id": n, "output": output}]  # fmt: skip

    first = [
        {"role": "user", "content": "go"},
        {"type": "reasoning", "id": "r1", "summary": []},
        *call("a", "data_add_pattern", "recorded"),
        *call("q", "ask_researcher", "yes, my shop"),
        *call("no", "propose_phase_change", "refused: not done"),
    ]
    assert folded(first) == first  # no phase was left: nothing changes
    beside = [
        {"type": "function_call", "call_id": "m", "name": "propose_phase_change",
         "arguments": "{}"},
        {"type": "function_call", "call_id": "b", "name": "data_seal", "arguments": "{}"},
        {"type": "function_call_output", "call_id": "m", "output": '{"phase": "verify"}'},
        {"type": "function_call_output", "call_id": "b", "output": "sealed"},
    ]  # fmt: skip
    now = call("c", "data_verify", "holds")
    out = folded([*first, *beside, *now])
    assert [i.get("call_id", i.get("role")) for i in out] == ["user", "q", "q", "m", "m", "c", "c"]
    assert out[4]["output"] == '{"phase": "verify"}' + PHASE_LEFT
    assert out[-2:] == now
    # every result still has its call, and every call its result
    made = {i["call_id"] for i in out if i.get("type") == "function_call"}
    assert made == {i["call_id"] for i in out if i.get("type") == "function_call_output"}


def test_a_move_made_in_run_together_folds_the_phase_left_and_keeps_the_next_ones_reads():
    """The tool's own words ask for it ("a move to the next phase and its first reads"), and the
    whole phase left was sent again at every later call."""
    from logos_agent.runtime import KEPT_RESULTS, PHASE_LEFT, TRIM_STEP, folded, trimmed

    def together(n, *made):
        calls = [{"tool": t, "why": "w", "arguments": "{}"} for t, _ in made]
        text = "\n\n".join(f"### {i}. {t}\n{o}" for i, (t, o) in enumerate(made, start=1))
        return [{"type": "function_call", "call_id": n, "name": "run_together",
                 "arguments": json.dumps({"calls": calls})},
                {"type": "function_call_output", "call_id": n, "output": text}]  # fmt: skip

    move, old, new = '{"phase": "b", "state": "s"}', "old " * 500, "new\n\n### 9. x\n" * 200
    items = [
        {"role": "user", "content": "go"},
        *together("a", ("read", old)),
        *together("m1", ("propose_phase_change", move), ("read", old)),
        *together("no", ("propose_phase_change", "refused: not done"), ("read", old)),
        *together("m2", ("note", old), ("propose_phase_change", move), ("read", new)),
    ]
    out = folded(items)
    assert [i.get("call_id", i.get("role")) for i in out] == ["user", "m1", "m1", "m2", "m2"]
    assert out[2]["output"] == f"### 1. propose_phase_change\n{move}"
    kept = f"### 2. propose_phase_change\n{move}{PHASE_LEFT}\n\n### 3. read\n"
    assert out[4]["output"] == kept + new
    # many calls later the read is a line like any other; the move with its state stays
    later = [x for n in range(KEPT_RESULTS + TRIM_STEP) for x in together(f"l{n}", ("read", "x"))]
    cut = trimmed(folded([*items, *later]))[4]["output"]
    assert cut.startswith(kept + "[an earlier result of read({})")
