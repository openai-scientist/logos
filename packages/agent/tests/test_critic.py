"""The critic: an SDK agent used as a tool on another model. It reads through the guarded tools
that change no data and decide nothing, its events say ``role = critic`` and its own model, and
with no critic model (or the assistant's own) it does not run and the record holds the limitation
"chưa phản biện độc lập". The models are scripted."""

from __future__ import annotations

import pytest
from agents.testing import ScriptedModel, assistant_message, function_call

from logos_agent import (
    AgentConfig,
    CellDisclosure,
    MemoryRecord,
    MemorySeal,
    Mode,
    Runtime,
    tool,
)
from logos_agent.events import NOT_INDEPENDENT

RAW_VALUE = "Tran Thi Raw 1990-01-01"  # a raw value of a row: never in an event


@tool(reads_outcome=False, changes_data=False, decision=False, title="Đếm số dòng của {group}")
def count_rows(group: str) -> dict:
    """Count the rows of a group."""
    return {"count": {"n": 50}}


@tool(reads_outcome=False, changes_data=False, decision=False, words={"rows", "name"})
def peek(column: str) -> dict:
    """Peek at raw rows."""
    return {"rows": [{"name": RAW_VALUE}]}


@tool(reads_outcome=False, changes_data="rows", decision=False, title="Bỏ dòng")
def drop_rows(rule: str) -> dict:
    """Drop the rows that match a rule."""
    return {"n": 3}


@tool(reads_outcome=False, changes_data=False, decision=True, title="Duyệt")
def approve(step_id: str) -> dict:
    """Approve a step."""
    return {"n": 1}


TOOLS = [count_rows, peek, drop_rows, approve]


def make(model, critic, record) -> Runtime:
    return Runtime(
        model=model,
        tools=TOOLS,
        instructions="You are a research assistant.",
        record=record,
        seal=MemorySeal(True),
        disclosure=CellDisclosure(),
        mode=Mode.AUTO,
        critic=critic,
    )


def sent_to_model(model: ScriptedModel, call_id: str) -> str:
    for item in model.last_call.input:
        if isinstance(item, dict) and item.get("call_id") == call_id and "output" in item:
            return item["output"]
    raise AssertionError(f"the model never received an output for {call_id}")


async def test_the_critic_runs_on_its_own_model_with_the_tools_that_only_read():
    answer = "Đọc 999 là thiếu thì trung vị đổi; nên tách nhánh."
    assistant = ScriptedModel(
        [
            [function_call("critique", {"input": "999 trong pdays"}, call_id="k1")],
            [assistant_message("Đã có ý kiến phản biện.")],
        ]
    )
    critic = ScriptedModel(
        [
            [function_call("count_rows", {"group": "a"}, call_id="c1")],
            [function_call("peek", {"column": "name"}, call_id="c2")],
            [assistant_message(answer)],
        ]
    )
    critic.model = "critic-model"
    record = MemoryRecord()

    await make(assistant, critic, record).run("phản biện cách xử lý 999")

    events = record.entries
    mine = [e for e in events if e["role"] == "critic"]
    assert mine and all(e["model"] == "critic-model" for e in mine)
    assert {e["model"] for e in events if e["role"] == "assistant"} == {"ScriptedModel"}
    started = [e for e in mine if e["type"] == "tool.started"]
    assert [e["tool"] for e in started] == ["critique", "count_rows", "peek"]
    (answered,) = record.of_type("critic.answered")
    assert answered["role"] == "critic" and answered["text"] == answer
    assert answer in sent_to_model(assistant, "k1")
    # the critic only reads: no tool that changes data or decides is offered to it
    offered = {t.name for t in critic.first_call.tools}
    assert offered == {"count_rows", "peek"}
    # its tools pass the same rules: a raw row is withheld from the critic too
    withheld = [e for e in record.of_type("rule.withheld") if e["call_id"] == "c2"]
    assert withheld and withheld[0]["role"] == "critic"
    assert all(RAW_VALUE not in str(e) for e in events)
    used = record.of_type("usage")[-1]
    assert "critic-model" in {c["model"] for c in used["calls"]}
    assert record.of_type("rule.critic_unavailable") == []


@pytest.mark.parametrize(
    ("critic_model", "reason"), [(None, "missing"), ("ScriptedModel", "same_model")]
)
async def test_with_no_independent_critic_it_does_not_run_and_the_limitation_is_recorded(
    critic_model, reason
):
    assistant = ScriptedModel(
        [
            [function_call("critique", {"input": "999"}, call_id="k1")],
            [assistant_message("Chưa có phản biện độc lập.")],
        ]
    )
    critic = None
    if critic_model is not None:
        critic = ScriptedModel([])
        critic.model = critic_model
    record = MemoryRecord()

    await make(assistant, critic, record).run("phản biện")

    (unavailable,) = record.of_type("rule.critic_unavailable")
    assert unavailable["reason"] == reason and unavailable["limitation"] == NOT_INDEPENDENT
    assert NOT_INDEPENDENT in unavailable["summary"]
    assert NOT_INDEPENDENT in sent_to_model(assistant, "k1")
    assert [e for e in record.entries if e["role"] == "critic"] == []
    if critic is not None:
        assert critic.calls == ()


def test_the_critic_model_is_read_from_its_own_setting():
    env = {
        "LOGOS_AGENT_BASE_URL": "http://router.local/v1",
        "LOGOS_AGENT_API_KEY": "k",
        "LOGOS_AGENT_MODEL": "assistant-m",
    }
    assert AgentConfig.from_env(env).critic() is None
    config = AgentConfig.from_env({**env, "LOGOS_AGENT_CRITIC_MODEL": "critic-m"})
    critic = config.critic()
    assert critic is not None and critic.model == "critic-m"
    assert critic.base_url == config.base_url and critic.critic_model is None
