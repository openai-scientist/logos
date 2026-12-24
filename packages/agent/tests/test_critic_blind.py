"""The critic's own runtime: no ``critique`` tool of its own; in the blind analysis a result that
holds the assistant's work is refused by a ``ToolOutputGuardrail``, even from a tool chosen by
mistake. The models are scripted."""

from __future__ import annotations

import json

from agents.testing import ScriptedModel, assistant_message, function_call

from logos_agent import (
    BLIND_REFUSED,
    CellDisclosure,
    MemoryRecord,
    Role,
    Runtime,
    tool,
)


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
        disclosure=CellDisclosure(),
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

    await runtime.run("analyse")

    assert json.loads(sent(model, "ok")) == {"source": "library", "findings": {"n": 4}}
    assert sent(model, "bad") == BLIND_REFUSED
    assert sent(model, "bad2") == BLIND_REFUSED
    refused = [e for e in record.of_type("rule.withheld") if e.get("reason") == "blind"]
    assert {e["call_id"] for e in refused} == {"bad", "bad2"}
    assert all(e["role"] == "critic" and e["model"] == "critic-model" for e in refused)
    # the record keeps what the model read: the refusal, never the assistant's work
    finished = {e["call_id"]: e for e in record.of_type("tool.finished")}
    for call_id in ("bad", "bad2"):
        assert finished[call_id]["sent_text"] == BLIND_REFUSED
        assert finished[call_id]["status"] == "refused"
        assert '"agent"' not in json.dumps(finished[call_id])
    # the critic has no critique tool of its own
    assert "critique" not in {t.name for t in model.first_call.tools}


async def test_out_of_the_blind_analysis_the_same_result_passes():
    model = ScriptedModel(
        [[function_call("misconfigured", {}, call_id="bad")], [assistant_message("done")]]
    )
    await critic_runtime(model, MemoryRecord(), blind=False).run("compare")
    assert json.loads(sent(model, "bad")) == {"source": "agent", "findings": {"n": 2}}


@tool(reads_outcome=False, changes_data=False, decision=False, words={"source", "agent", "notes"})
def agent_notes() -> dict:
    """A read the same call may repeat: the assistant's notes."""
    return {"source": "agent", "notes": {"n": 7}}


async def test_the_same_call_again_after_a_blind_refusal_is_refused_again():
    """A refused result is never kept to answer its twin, and nothing of it is on the record."""
    model = ScriptedModel(
        [
            [function_call("agent_notes", {}, call_id="n1")],
            [function_call("agent_notes", {}, call_id="n2")],
            [assistant_message("done")],
        ]
    )
    record = MemoryRecord()
    runtime = Runtime(
        model=model, tools=[agent_notes], instructions="You are the independent analyst.",
        record=record, disclosure=CellDisclosure(), role=Role.CRITIC, blind=True,
    )  # fmt: skip
    await runtime.run("analyse")
    assert sent(model, "n1") == sent(model, "n2") == BLIND_REFUSED
    for event in record.of_type("tool.finished"):
        assert not {"rows_shown", "result_sha256", "result", "repeated"} & set(event), event


def test_the_assistants_work_quoted_as_json_text_is_still_its_work():
    from logos_agent.runtime import assistant_work

    quoted = json.dumps({"note": "already ran", "result": json.dumps({"source": "agent"})})
    assert assistant_work(quoted)
    assert not assistant_work({"note": "plain words about an agent"})
