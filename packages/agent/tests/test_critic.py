"""The critic is not a tool of the assistant's turn: the independent critique runs after the turn,
on its own model, read from its own setting. The models are scripted."""

from __future__ import annotations

from agents.testing import ScriptedModel, assistant_message

from logos_agent import (
    AgentConfig,
    CellDisclosure,
    MemoryRecord,
    MemorySeal,
    Mode,
    Runtime,
    tool,
)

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


async def test_the_assistant_has_no_critic_inside_its_turn():
    """The independent critique runs after the turn (the platform's critic): the assistant's
    runtime offers no ``critique`` tool, so no critic event comes from a turn."""
    assistant = ScriptedModel([[assistant_message("Xong.")]])
    record = MemoryRecord()
    runtime = Runtime(
        model=assistant,
        tools=TOOLS,
        instructions="You are a research assistant.",
        record=record,
        seal=MemorySeal(True),
        disclosure=CellDisclosure(),
        mode=Mode.AUTO,
    )
    await runtime.run("phản biện cách xử lý 999")
    offered = {t.name for t in assistant.first_call.tools}
    assert "critique" not in offered and offered >= {"count_rows", "peek"}
    assert [e for e in record.entries if e["role"] == "critic"] == []
    assert record.of_type("critic.answered") == record.of_type("rule.critic_unavailable") == []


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
