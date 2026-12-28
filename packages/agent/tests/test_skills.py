"""Skills come from a source, never a directory: the instructions hold only their index (the
platform's first, a project's under its label), ``read_skill`` gives the whole text and the source
records the read with its version and hash, an unknown name gives a structured error, and the
critic sees only the platform's Skills."""

from __future__ import annotations

import json

from agents.testing import ScriptedModel, assistant_message, function_call

from logos_agent import (
    LIST_SKILLS,
    PROJECT_LABEL,
    READ_SKILL,
    CellDisclosure,
    MemoryRecord,
    Role,
    Runtime,
    Skill,
    StaticSkills,
    parse_skill,
    skill_sha256,
)

BODY = "Give both readings of a 999: a code, or a real value. " * 10


def _skills() -> StaticSkills:
    codes = parse_skill(
        f"---\nname: codes-and-zeros\ndescription: When a value may be a code.\n"
        f"stages: data\n---\n\n{BODY}"
    )
    return StaticSkills(
        [
            Skill(**{**codes.__dict__, "version": 2}),
            Skill("unit-of-observation", "Before you seal.", "What one row is.", version=1),
            Skill("our-codebook", "Our own codes.", "Ours.", scope="project", version=1),
        ]
    )


def _runtime(model, skills, role=Role.ASSISTANT):
    return Runtime(
        model=model,
        tools=[],
        instructions="You are a research assistant.",
        record=MemoryRecord(),
        disclosure=CellDisclosure(min_cell=5),
        role=role,
        skills=skills,
    )


def _sent(model, call_id):
    for item in model.last_call.input:
        if isinstance(item, dict) and item.get("call_id") == call_id and "output" in item:
            return item["output"]
    raise AssertionError(call_id)


async def test_read_skill_gives_the_text_and_the_source_records_version_and_hash():
    model = ScriptedModel(
        [
            [function_call(READ_SKILL, {"name": "codes-and-zeros"}, call_id="read")],
            [function_call(READ_SKILL, {"name": "no-such-skill"}, call_id="missing")],
            [function_call(LIST_SKILLS, {"query": "codes"}, call_id="list")],
            [assistant_message("done")],
        ]
    )
    source = _skills()
    rt = _runtime(model, source)
    async for _ in rt.stream("what is 999?", turn_id="turn-1"):
        pass
    read = json.loads(_sent(model, "read"))
    assert read["name"] == "codes-and-zeros" and read["text"] == BODY.strip()
    assert read["version"] == "2" and read["source"] == "platform"
    expected = skill_sha256(
        "codes-and-zeros", "When a value may be a code.", ["data"], BODY.strip()
    )
    assert read["sha256"] == expected
    assert source.reads[0] == {
        "name": "codes-and-zeros",
        "version": 2,
        "sha256": expected,
        "turn": "turn-1",
    }
    missing = json.loads(_sent(model, "missing"))
    assert missing["error"] == "unknown_skill" and missing["name"] == "no-such-skill"
    assert missing["available"] == ["codes-and-zeros", "our-codebook", "unit-of-observation"]
    listed = json.loads(_sent(model, "list"))
    assert list(listed) == ["codes-and-zeros", "our-codebook"]
    assert listed["our-codebook"] == f"Our own codes. (source: {PROJECT_LABEL})"


async def test_the_critic_cannot_read_a_project_skill():
    critic = ScriptedModel(
        [
            [function_call(READ_SKILL, {"name": "our-codebook"}, call_id="c")],
            [assistant_message("no")],
        ]
    )
    source = _skills()
    rt = _runtime(critic, source, role=Role.CRITIC)
    assert "- codes-and-zeros:" in rt.instructions
    assert "our-codebook" not in rt.instructions and PROJECT_LABEL not in rt.instructions
    await rt.run("check it")
    refused = json.loads(_sent(critic, "c"))
    assert refused["error"] == "unknown_skill" and "our-codebook" not in refused["available"]
    assert source.reads == []
