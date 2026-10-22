"""Prompt files: one YAML per step with ``system`` and ``user`` and ``{{name}}`` placeholders."""

import re
from functools import cache
from pathlib import Path
from typing import Any

import yaml

_DIR = Path(__file__).parent / "prompts"
_PLACEHOLDER = re.compile(r"\{\{(\w+)\}\}")


@cache
def load(step: str) -> dict[str, str]:
    return yaml.safe_load((_DIR / f"{step}.yaml").read_text("utf-8"))


def render(template: str, **values: object) -> str:
    """Fill ``{{name}}``; a name without a value is a bug in the caller, so it raises."""
    return _PLACEHOLDER.sub(lambda m: str(values[m.group(1)]), template)


def lead_feedback(ctx: Any) -> str:
    """The research lead's send-back notes and findings of this run (``inputs.feedback``), as text
    for a model's ``notes``; ``""`` when there is none."""
    lines: list[str] = []
    for item in ctx.request.inputs.feedback:
        if item.note and item.note.strip():
            lines.append(item.note.strip())
        for f in item.findings:
            hint = f" (suggestion: {f.suggestion})" if f.suggestion else ""
            lines.append(f"{f.finding_id} {f.anchor.locator}: {f.issue}{hint}")
    if not lines:
        return ""
    bullets = "\n".join(f"- {x}" for x in lines)
    return f"Feedback from the research lead:\n{bullets}"


def with_lead_feedback(notes: str, ctx: Any) -> str:
    """``notes`` followed by the research lead's feedback."""
    return "\n".join(part for part in (notes, lead_feedback(ctx)) if part)
