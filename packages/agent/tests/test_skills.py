"""Skills: the instructions hold only their index, ``read_skill`` gives the whole text, an
unknown name gives a structured error, and the critic gets the same index and tool."""

from __future__ import annotations

import json

import pytest
from agents.testing import ScriptedModel, assistant_message, function_call

from logos_agent import (
    READ_SKILL,
    CellDisclosure,
    MemoryRecord,
    MemorySeal,
    Mode,
    Role,
    Runtime,
    SkillError,
    load_skills,
    read_skills,
)

BODY = "Give both readings of a 999: a code, or a real value. " * 10


def _skills(tmp_path):
    (tmp_path / "codes.md").write_text(
        f"---\nname: codes-and-zeros\nwhen: When a value may be a code.\n---\n\n{BODY}",
        encoding="utf-8",
    )
    (tmp_path / "units.md").write_text(
        "---\nname: unit-of-observation\nwhen: Before you seal.\n---\n\nWhat one row is.",
        encoding="utf-8",
    )
    return tmp_path


def _runtime(model, skills, role=Role.ASSISTANT):
    return Runtime(
        model=model,
        tools=[],
        instructions="You are a research assistant.",
        record=MemoryRecord(),
        seal=MemorySeal(),
        disclosure=CellDisclosure(),
        mode=Mode.TOGETHER,
        role=role,
        skills=skills,
    )


def _sent(model, call_id):
    for item in model.last_call.input:
        if isinstance(item, dict) and item.get("call_id") == call_id and "output" in item:
            return item["output"]
    raise AssertionError(call_id)


def test_the_instructions_hold_the_index_and_not_the_text(tmp_path):
    rt = _runtime(ScriptedModel([[assistant_message("ok")]]), _skills(tmp_path))
    assert "## Skills" in rt.instructions
    assert "- codes-and-zeros: When a value may be a code." in rt.instructions
    assert "- unit-of-observation: Before you seal." in rt.instructions
    assert BODY.strip() not in rt.instructions
    assert READ_SKILL in rt.specs


def test_the_critic_gets_the_index_and_the_tool(tmp_path):
    rt = _runtime(ScriptedModel([[assistant_message("ok")]]), _skills(tmp_path), Role.CRITIC)
    assert "- codes-and-zeros:" in rt.instructions and READ_SKILL in rt.specs


async def test_read_skill_gives_the_whole_text_and_an_unknown_name_a_structured_error(tmp_path):
    model = ScriptedModel(
        [
            [function_call(READ_SKILL, {"name": "codes-and-zeros"}, call_id="read")],
            [function_call(READ_SKILL, {"name": "no-such-skill"}, call_id="missing")],
            [assistant_message("done")],
        ]
    )
    rt = _runtime(model, _skills(tmp_path))
    await rt.run("what is 999?")
    read = json.loads(_sent(model, "read"))
    assert read["name"] == "codes-and-zeros" and read["text"] == BODY.strip()
    missing = json.loads(_sent(model, "missing"))
    assert missing["error"] == "unknown_skill" and missing["name"] == "no-such-skill"
    assert missing["available"] == ["codes-and-zeros", "unit-of-observation"]


def test_a_shipped_skill_needs_its_frontmatter(tmp_path):
    (tmp_path / "bare.md").write_text("No frontmatter here.", encoding="utf-8")
    assert [s.name for s in read_skills(tmp_path)] == ["bare"]  # read, under its file name
    with pytest.raises(SkillError, match="name and when"):
        read_skills(tmp_path, strict=True)
    assert load_skills(tmp_path).endswith("- bare")
