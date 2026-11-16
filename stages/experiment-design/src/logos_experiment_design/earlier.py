"""The answers the researcher gave in earlier runs of the project on the same dataset file, offered
back in the question that asks them again.

The Platform sends them in the project views (``earlier_answers``). They are words for the
question only: nothing here settles a column, and only the researcher's answer in this run does.
A column whose answer changed between runs says so, so the researcher sees the change."""

from __future__ import annotations

from logos_contract.artifacts import EarlierAnswer
from logos_engine.context import RunContext
from logos_engine.harness import load_views

TIMING = "timing"
_SHORT = 8


def earlier_timing(ctx: RunContext) -> dict[str, EarlierAnswer]:
    """The newest earlier timing answer of each column, by the column or order the question
    lists; empty on a first run or without views."""
    views = load_views(ctx)
    if views is None:
        return {}
    return {a.column: a for a in views.earlier_answers if a.topic == TIMING}


def offered(answer: EarlierAnswer | None) -> str:
    """The words that offer one earlier answer back, or nothing without one."""
    if answer is None:
        return ""
    asked = f' to "{answer.question}"' if answer.question else ""
    changed = (
        f" Before that you answered {', '.join(answer.earlier_words)}, so your answer changed."
        if answer.earlier_words
        else ""
    )
    return (
        f" In an earlier run on this same file (run {answer.run_id[:_SHORT]}) you answered "
        f"{answer.word}{asked}. Is it still true? Nothing is kept until you answer again."
        f"{changed}"
    )
