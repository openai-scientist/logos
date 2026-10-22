"""Model calls: ``logos_engine.run_call_blocking`` with the ``submit`` tool, and the helpers that
turn per-item errors into the problems a rejected answer sends back and into the step's log."""

from logos_engine.structured import SUBMIT, obj, strings

from logos_dataset.prompts import render

REPAIRS = 1  # a rejected answer is sent back once; the next try keeps what is valid

__all__ = ["REPAIRS", "SUBMIT", "obj", "repair_errors", "repair_problems", "strings"]


def repair_problems(template: str, errors: dict[str, list[str]] | list[str]) -> list[str]:
    """The lines of the rendered repair text: its wording, then one ``- label: errors`` line per
    item (``- error`` for a list)."""
    if isinstance(errors, dict):
        lines = [f"- {label}: {'; '.join(found)}" for label, found in errors.items()]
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
