"""Skills: Markdown files an agent reads when it needs them.

Each file opens with a frontmatter of ``name`` and ``when`` (one line: when to read it). The
agent's instructions hold only the index of the Skills, one line each (``load_skills``); the tool
``read_skill`` gives the whole text of one. A Skill guides; it never guards. The runtime's rules
run on every tool call whatever a Skill says.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .runtime import ToolSpec


READ_SKILL = "read_skill"
UNKNOWN_SKILL = "unknown_skill"


class SkillError(ValueError):
    """A Skill file without its frontmatter of ``name`` and ``when``."""


@dataclass(frozen=True)
class Skill:
    name: str
    when: str
    text: str
    path: Path


def _frontmatter(path: Path) -> tuple[dict[str, str], str]:
    raw = path.read_text(encoding="utf-8")
    lines = raw.splitlines()
    if not lines or lines[0].strip() != "---":
        return {}, raw.strip()
    try:
        end = next(i for i in range(1, len(lines)) if lines[i].strip() == "---")
    except StopIteration as error:
        raise SkillError(f"{path.name}: the frontmatter does not close") from error
    fields: dict[str, str] = {}
    for line in lines[1:end]:
        key, sep, value = line.partition(":")
        if sep:
            fields[key.strip()] = value.strip().strip('"')
    return fields, "\n".join(lines[end + 1 :]).strip()


def read_skill_file(path: Path, *, strict: bool = False) -> Skill:
    """One Skill. Without a frontmatter its name is the file's stem and ``when`` is empty;
    ``strict`` makes that an error (a Skill shipped with the product has both)."""
    fields, body = _frontmatter(path)
    if strict and not (fields.get("name") and fields.get("when")):
        raise SkillError(f"{path.name}: the frontmatter needs name and when")
    return Skill(fields.get("name") or path.stem, fields.get("when", ""), body, path)


def read_skills(directory: Path, *, strict: bool = False) -> list[Skill]:
    """The Skills of ``directory`` (its ``*.md`` files), in name order."""
    return [read_skill_file(p, strict=strict) for p in sorted(Path(directory).glob("*.md"))]


def load_skills(directory: Path) -> str:
    """The index of the Skills of ``directory`` for an agent's instructions: one line each, its
    name and when to read it, and how to read one. Empty when there is none."""
    skills = read_skills(directory)
    if not skills:
        return ""
    lines = [f"- {s.name}: {s.when}" if s.when else f"- {s.name}" for s in skills]
    return (
        "## Skills\n\nGuides on method you can read with the tool "
        f"`{READ_SKILL}(name)` before you decide. Read the one that fits; they guide, the rules "
        "of your tools still hold.\n\n" + "\n".join(lines)
    )


def read_skill_tool(directory: Path) -> ToolSpec:
    """The tool that gives the whole text of one Skill of ``directory``; an unknown name gives a
    structured error with the names there are."""
    from .runtime import Result, tool  # the runtime reads this module's index first

    skills = {s.name: s for s in read_skills(directory)}

    @tool(reads_outcome=False, changes_data=False, decision=False, name=READ_SKILL)
    def read_skill(name: str):  # noqa: ANN202 - the SDK reads the hints of this module
        """The whole text of one Skill, by its name in the index of your instructions."""
        found = skills.get(name)
        available = sorted(skills)
        if found is None:
            return Result(
                {"error": UNKNOWN_SKILL, "name": name, "available": available},
                words=["error", "name", "available", UNKNOWN_SKILL, name, *available],
            )
        return Result(
            {"name": found.name, "when": found.when, "text": found.text},
            words=["name", "when", "text", found.name, found.when, found.text],
        )

    return read_skill
