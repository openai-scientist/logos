"""The critic's own runtime: no ``critique`` tool of its own; in the blind analysis a result that
holds the assistant's work is refused by a ``ToolOutputGuardrail``, even from a tool chosen by
mistake; the assistant's ``critique`` tool gives the critic the Study Record's brief, not the
assistant's summary, and its run is traced. The models are scripted."""

from __future__ import annotations

import json

from agents.testing import ScriptedModel, assistant_message, function_call

from logos_agent import (
    BLIND_REFUSED,
    CellDisclosure,
    MemoryRecord,
    MemorySeal,
    Mode,
    Role,
    Runtime,
    tool,
)

SECRET = "assistant-said-drop-pdays"


@tool(
    reads_outcome=False, changes_data=False, decision=False, words={"source", "library", "findings"}
)
def library_findings() -> dict:
    """The findings of the library."""
    return {"source": "library", "findings": {"n": 4}}


@tool(
    reads_outcome=False, changes_data=False, decision=False, words={"source", "agent", "findings"}
)
def misconfigured() -> dict:
    """A tool that should not be in the blind analysis: it shows the assistant's findings."""
    return {"source": "agent", "findings": {"n": 2}}


@tool(reads_outcome=False, changes_data=False, decision=False, words={"role", "assistant", "steps"})
def assistant_steps() -> dict:
    """Another one: the assistant's steps."""
    return {"steps": {"n": 1}, "role": "assistant"}


def sent(model: ScriptedModel, call_id: str) -> str:
    for call in model.calls:
        for item in call.input:
            if isinstance(item, dict) and item.get("call_id") == call_id and "output" in item:
                return item["output"]
    raise AssertionError(call_id)


def critic_runtime(model, record, *, blind=True) -> Runtime:
    return Runtime(
        model=model,
        tools=[library_findings, misconfigured, assistant_steps],
        instructions="You are the independent analyst.",
        record=record,
        seal=MemorySeal(True),
        disclosure=CellDisclosure(),
        mode=Mode.TOGETHER,
        role=Role.CRITIC,
        blind=blind,
    )


async def test_the_blind_guardrail_refuses_the_assistants_work_even_from_a_wrong_tool():
    model = ScriptedModel(
        [
            [function_call("library_findings", {}, call_id="ok")],
            [function_call("misconfigured", {}, call_id="bad")],
            [function_call("assistant_steps", {}, call_id="bad2")],
            [assistant_message("done")],
        ]
    )
    model.model = "critic-model"
    record = MemoryRecord()
    runtime = critic_runtime(model, record)

    await runtime.run("phân tích")

    assert json.loads(sent(model, "ok")) == {"source": "library", "findings": {"n": 4}}
    assert sent(model, "bad") == BLIND_REFUSED
    assert sent(model, "bad2") == BLIND_REFUSED
    refused = [e for e in record.of_type("rule.withheld") if e.get("reason") == "blind"]
    assert {e["call_id"] for e in refused} == {"bad", "bad2"}
    assert all(e["role"] == "critic" and e["model"] == "critic-model" for e in refused)
    # the critic has no critique tool of its own
    assert "critique" not in {t.name for t in model.first_call.tools}


async def test_out_of_the_blind_analysis_the_same_result_passes():
    model = ScriptedModel(
        [[function_call("misconfigured", {}, call_id="bad")], [assistant_message("done")]]
    )
    await critic_runtime(model, MemoryRecord(), blind=False).run("so sánh")
    assert json.loads(sent(model, "bad")) == {"source": "agent", "findings": {"n": 2}}


async def test_the_critique_tool_gives_the_critic_the_records_brief_and_is_traced():
    brief = "Phiên bản dữ liệu dv-1; mục đích: dự đoán; niêm phong: tail_by_order 0.2."
    assistant = ScriptedModel(
        [
            [function_call("critique", {"input": SECRET}, call_id="k1")],
            [assistant_message("ok")],
        ]
    )
    critic = ScriptedModel([[assistant_message("Không thấy cách khác.")]])
    critic.model = "critic-model"
    record = MemoryRecord()
    runtime = Runtime(
        model=assistant,
        tools=[library_findings],
        instructions="You are a research assistant.",
        record=record,
        seal=MemorySeal(True),
        disclosure=CellDisclosure(),
        critic=critic,
        critic_brief=lambda: brief,
    )

    await runtime.run("phản biện")

    given = json.dumps([i for i in critic.first_call.input], ensure_ascii=False, default=str)
    assert brief in given
    used = record.of_type("usage")[-1]
    assert "critic-model" in {c["model"] for c in used["calls"]}
    # the critic's run is traced: its agent span is in the turn's local trace
    names = {s.get("name") for s in used["spans"]}
    assert "critic" in names, used["spans"]
