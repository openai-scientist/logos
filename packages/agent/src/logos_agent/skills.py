"""Skills: Markdown files whose text joins the agent's instructions.

A Skill guides; it never guards. The runtime's rules run on every tool call whatever a Skill says.
"""

from __future__ import annotations

from pathlib import Path


def load_skills(directory: Path) -> str:
    """The ``*.md`` files of ``directory``, in name order, each under its file name."""
    parts = []
    for path in sorted(Path(directory).glob("*.md")):
        text = path.read_text(encoding="utf-8").strip()
        if text:
            parts.append(f"## Skill: {path.stem}\n\n{text}")
    return "\n\n".join(parts)
