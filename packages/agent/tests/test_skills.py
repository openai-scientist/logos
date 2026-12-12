"""Skills come from a source, never a directory: the instructions hold only their index (the
platform's first, a project's under its label), ``read_skill`` gives the whole text and the source
records the read with its version and hash, an unknown name gives a structured error, and the
critic sees only the platform's Skills."""

from __future__ import annotations

import inspect
import json

import pytest
from agents.testing import ScriptedModel, assistant_message, function_call

from logos_agent import (
    LIST_SKILLS,
    PROJECT_LABEL,
    READ_SKILL,
    CellDisclosure,
    MemoryRecord,
    Mode,
    Role,
    Runtime,
    Skill,
    SkillError,
    StaticSkills,
    parse_skill,
    skill_sha256,
)
from logos_agent import skills as skills_module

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


def test_the_instructions_hold_the_index_and_not_the_text():
    rt = _runtime(ScriptedModel([[assistant_message("ok")]]), _skills())
    assert "## Skills" in rt.instructions
    assert "- codes-and-zeros: When a value may be a code." in rt.instructions
    assert BODY.strip() not in rt.instructions
    assert {READ_SKILL, LIST_SKILLS} <= set(rt.specs)
    # the project's Skill comes after the platform's, under its label
    label = rt.instructions.index(PROJECT_LABEL)
    assert rt.instructions.index("- unit-of-observation") < label
    assert rt.instructions.index("- our-codebook") > label


def test_the_critic_sees_only_the_platform_skills():
    rt = _runtime(ScriptedModel([[assistant_message("ok")]]), _skills(), Role.CRITIC)
    assert "- codes-and-zeros:" in rt.instructions and READ_SKILL in rt.specs
    assert "our-codebook" not in rt.instructions and PROJECT_LABEL not in rt.instructions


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


async def test_read_skill_reads_several_in_one_call_and_names_the_unknown():
    model = ScriptedModel(
        [
            [
                function_call(
                    READ_SKILL,
                    {"name": "codes-and-zeros", "also": ["unit-of-observation", "nope"]},
                    call_id="many",
                )
            ],
            [assistant_message("done")],
        ]
    )
    source = _skills()
    rt = _runtime(model, source)
    async for _ in rt.stream("read them", turn_id="turn-1"):
        pass
    read = json.loads(_sent(model, "many"))
    assert read["codes-and-zeros"] == BODY.strip() and "unit-of-observation" in read
    assert read["sources"][0].startswith("codes-and-zeros: platform v2 ")
    assert read["unknown"] == ["nope"] and read["error"] == "unknown_skill"
    assert [r["name"] for r in source.reads] == ["codes-and-zeros", "unit-of-observation"]


async def test_the_critic_cannot_read_a_project_skill():
    critic = ScriptedModel(
        [
            [function_call(READ_SKILL, {"name": "our-codebook"}, call_id="c")],
            [assistant_message("no")],
        ]
    )
    source = _skills()
    rt = _runtime(critic, source, role=Role.CRITIC)
    await rt.run("check it")
    refused = json.loads(_sent(critic, "c"))
    assert refused["error"] == "unknown_skill" and "our-codebook" not in refused["available"]
    assert source.reads == []


def test_a_skill_needs_its_frontmatter_and_when_is_read_as_the_description():
    with pytest.raises(SkillError, match="name and description"):
        parse_skill("No frontmatter here.")
    old = parse_skill("---\nname: bare\nwhen: Always.\n---\n\nText.")
    assert old.description == "Always." and old.stages == ()
    many = parse_skill("---\nname: x\ndescription: d\nstages: [data, design]\n---\nT")
    assert many.stages == ("data", "design") and many.applies_to("data")
    assert not many.applies_to("question")


def test_the_skills_module_reads_no_directory():
    code = inspect.getsource(skills_module)
    assert "pathlib" not in code and "glob(" not in code and "read_text" not in code
