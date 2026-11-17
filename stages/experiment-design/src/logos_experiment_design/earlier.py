"""The answers the researcher gave earlier on the same dataset file, in an earlier run or in an
earlier stage run of this run, used again.

The Platform sends them in the project views (``earlier_answers``). An answer is the researcher's
own: when this run asks the same thing on the same file, code takes the earlier answer as the
answer, says so in the plan and in the lock question with where it was given, and the researcher
can still change it. A timing answer is about one column and the exposures it was asked against,
so it is used column by column: a column never asked, or asked against other exposures, is asked,
with the earlier word shown beside it. A column whose answer changed between runs says so, so the
researcher sees the change."""

from __future__ import annotations

from typing import Any

from logos_contract.artifacts import EarlierAnswer
from logos_engine.context import RunContext
from logos_engine.harness import Actor, Workspace, earlier_answers_of, where_answered

from logos_experiment_design.workspace import margin_said

TIMING = "timing"
MARGIN = "margin"
#: The workspace object that lists each earlier answer code used in place of a question:
#: ``{topic: {subject: {"word": ..., "where": ..., "run_id": ..., "record_id": ...}}}``.
CARRIED = "carried_answers"


def earlier_timing(ctx: RunContext) -> dict[str, EarlierAnswer]:
    """The newest earlier timing answer of each column; empty on a first run or without views."""
    return earlier_answers_of(ctx, TIMING)


def earlier_margins(ctx: RunContext) -> dict[str, EarlierAnswer]:
    """The newest earlier margin of each pair ``exposure|outcome``; empty without views."""
    return earlier_answers_of(ctx, MARGIN)


#: Why a column with an earlier answer is asked: the earlier question was about something else.
OTHER_QUESTION = "That question asked about other exposures, so answer again."
#: Why it is asked although the earlier answer fits: the agent put the question again to let the
#: researcher change it.
ASKED_TO_CHANGE = "It is asked again so you can keep it or change it."


def offered(ctx: RunContext, answer: EarlierAnswer | None, why: str = OTHER_QUESTION) -> str:
    """The words that show one earlier answer beside a question that is asked again, with
    ``why`` it is asked, or nothing without one."""
    if answer is None:
        return ""
    asked = f' to "{answer.question}"' if answer.question else ""
    changed = (
        f" Before that you answered {', '.join(answer.earlier_words)}, so your answer changed."
        if answer.earlier_words
        else ""
    )
    return f" You answered {answer.word}{asked} {where_answered(ctx, answer)}. {why}{changed}"


def note_carried(
    ctx: RunContext, ws: Workspace, topic: str, subject: str, answer: EarlierAnswer
) -> None:
    """Record that code used ``answer`` as the researcher's answer about ``subject``."""
    held = dict(ws.get(CARRIED) or {})
    entry = {
        "word": answer.word,
        "where": where_answered(ctx, answer),
        "run_id": answer.run_id,
        "record_id": answer.record_id,
    }
    held[topic] = {**(held.get(topic) or {}), subject: entry}
    ws.put(CARRIED, held, Actor.code)


def carried_of(ws: Workspace, topic: str) -> dict[str, dict[str, Any]]:
    """The earlier answers code used for ``topic``, by subject."""
    return dict((ws.get(CARRIED) or {}).get(topic) or {})


def drop_carried(ws: Workspace, topic: str, subject: str | None = None) -> None:
    """Forget that code used an earlier answer of ``topic`` (of one subject when named): the
    researcher answered the question again."""
    held = dict(ws.get(CARRIED) or {})
    if topic not in held:
        return
    kept = {} if subject is None else {k: v for k, v in held[topic].items() if k != subject}
    held = {**held, topic: kept} if kept else {k: v for k, v in held.items() if k != topic}
    ws.put(CARRIED, held, Actor.code)


def carried_lines(ws: Workspace) -> list[str]:
    """One line per earlier answer the plan uses, for the lock question: what the researcher said,
    where, and how to change it."""
    lines = []
    for subject, entry in sorted(carried_of(ws, TIMING).items()):
        lines.append(
            f"- timing of {subject}: {entry['word']}, your answer {entry['where']} to the same "
            "question on this file"
        )
    for subject, entry in sorted(carried_of(ws, MARGIN).items()):
        # the value as the researcher typed it, with its unit when code converted it
        said = margin_said(ws, subject) or entry["word"]
        lines.append(
            f"- smallest effect that matters for {subject}: {said}, your answer "
            f"{entry['where']} to the same question on this file"
        )
    if not lines:
        return []
    return [
        "Your earlier answers this plan uses (you were not asked again):",
        *lines,
        "To change one, answer no and say which: the question is put to you again.",
    ]
