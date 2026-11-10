"""Model calls: ``logos_engine.run_call_blocking`` with the ``submit`` tool, and the helpers that
turn per-item errors into the problems a rejected answer sends back and into the step's log."""

import json
from typing import Any

from logos_engine import observe
from logos_engine.structured import SUBMIT, obj, strings

from logos_dataset.prompts import render

REPAIRS = 1  # a rejected answer is sent back once; the next try keeps what is valid

_KEPT = "kept"

__all__ = [
    "REPAIRS",
    "SUBMIT",
    "drop_empty",
    "keep",
    "kept",
    "obj",
    "prompt_json",
    "repair_errors",
    "repair_problems",
    "strings",
]


def prompt_json(value: Any) -> str:
    """``value`` as the JSON a prompt shows."""
    return json.dumps(value, ensure_ascii=False, allow_nan=False)


def drop_empty(item: dict[str, Any]) -> dict[str, Any]:
    """``item`` without the fields a prompt need not show: None, an empty list or mapping."""
    return {k: x for k, x in item.items() if x not in (None, [], {})}


def keep(trace: Any, items: dict[str, Any]) -> None:
    """Record, from a check that rejects an answer, its valid items by label. They go into the
    call's log, so a later try (or a replay after a pause) still has them: see ``kept``."""
    tried = len(trace.rejections)
    observe(
        _KEPT,
        [
            json.dumps([tried, position, label, value], sort_keys=True)
            for position, (label, value) in enumerate(items.items())
        ],
    )


def kept(trace: Any) -> dict[str, Any]:
    """The items ``keep`` recorded, by label in the model's order; a later try's item wins."""
    found = sorted((json.loads(entry) for entry in trace.seen(_KEPT)), key=lambda e: e[:2])
    return {label: value for _, _, label, value in found}


def repair_problems(template: str, errors: dict[str, list[str]] | list[str]) -> list[str]:
    """The lines of the rendered repair text: its wording, then one ``- label: errors`` line per
    item (``- error`` for a list)."""
    if isinstance(errors, dict):
        lines = [f"- {label}: {error}" for label, found in errors.items() for error in found]
    else:
        lines = [f"- {found}" for found in errors]
    text = render(template, errors="\n".join(" ".join(x.split()) for x in lines))
    return [line for line in text.splitlines() if line.strip()]


def repair_errors(problems: list[str]) -> dict[str, list[str]]:
    """The ``- label: errors`` lines of a rejection, by label (a line with no label: ``""``)."""
    found: dict[str, list[str]] = {}
    for line in problems:
        if line.startswith("- "):
            label, sep, rest = line[2:].partition(": ")
            found.setdefault(label if sep else "", []).append(rest if sep else label)
    return found
