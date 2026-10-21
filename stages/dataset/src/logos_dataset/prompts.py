"""Prompt files: one YAML per step with ``system`` and ``user`` and ``{{name}}`` placeholders."""

import re
from functools import cache
from pathlib import Path

import yaml

_DIR = Path(__file__).parent / "prompts"
_PLACEHOLDER = re.compile(r"\{\{(\w+)\}\}")


@cache
def load(step: str) -> dict[str, str]:
    return yaml.safe_load((_DIR / f"{step}.yaml").read_text("utf-8"))


def render(template: str, **values: object) -> str:
    """Fill ``{{name}}``; a name without a value is a bug in the caller, so it raises."""
    return _PLACEHOLDER.sub(lambda m: str(values[m.group(1)]), template)
