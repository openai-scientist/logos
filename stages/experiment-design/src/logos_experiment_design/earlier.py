"""The answers the researcher gave earlier on the same dataset file, in an earlier run or in an
earlier stage run of this run, used again.

The Platform sends them in the project views: the order of a column settled in an earlier run as
a premise with the exposure it was settled against (``premises``), the rest as answers
(``earlier_answers``). An answer is the researcher's own: when this run asks the same thing on the
same file, code takes the earlier answer as the answer, says so in the plan and in the lock
question with where it was given, and the researcher can still change it. An order is about one
column and one exposure, so it is used column by column: a settled order holds for a hypothesis
with the same exposure, whatever question it answered; a column never asked, or settled against
another exposure, is asked, with the earlier word shown beside it. A column whose answer changed
between runs says so, so the researcher sees the change."""

from __future__ import annotations

from typing import Any

from logos_contract.artifacts import EarlierAnswer, SettledPremise, carried_from
from logos_contract.handoff_decisions import COLUMN_TIME, Decision
from logos_engine.context import RunContext
from logos_engine.decisions import researcher_answer
from logos_engine.harness import Actor, Workspace, earlier_answers_of, load_views, where_answered

from logos_experiment_design import ledger
from logos_experiment_design.workspace import hypotheses_of, margin_said

TIMING = "timing"
MARGIN = "margin"
#: The workspace object that lists each earlier answer code used in place of a question:
#: ``{topic: {subject: {"word": ..., "where": ..., "run_id": ..., "record_id": ...}}}``.
CARRIED = "carried_answers"


#: The researcher's word on the timing question for each tier a settled order holds.
WORD_OF_TIER = {"before": "before", "after": "after"}


def settled_orders(ctx: RunContext) -> list[SettledPremise]:
    """The orders the researcher settled on this file in earlier runs, each with the exposure it
    was settled against, oldest first; empty without views."""
    views = load_views(ctx)
    if views is None:
        return []
    found = [
        p
        for p in views.premises
        if p.record.kind == COLUMN_TIME and p.record.value in WORD_OF_TIER and p.exposure
    ]
    return sorted(found, key=lambda p: p.settled_at)


def as_answer(premise: SettledPremise) -> EarlierAnswer:
    """A settled order as the earlier answer it is: the word, where it was settled, and the
    question it answered, or the exposure it was about when the question is not known."""
    column = premise.record.subject
    about = f"when {column} was recorded relative to {', '.join(premise.exposure)}"
    return EarlierAnswer(
        topic=TIMING,
        column=column,
        word=WORD_OF_TIER[str(premise.record.value)],
        run_id=premise.run_id,
        record_id=premise.record_id,
        question=premise.question or about,
    )


def settled_for(
    premises: list[SettledPremise], column: str, exposures: list[list[str]]
) -> EarlierAnswer | None:
    """The researcher's settled order of ``column`` when it holds for every exposure in
    ``exposures`` with one word: an order settled against another exposure never holds here."""
    if not exposures:
        return None
    held = {
        tuple(sorted(p.exposure)): p for p in premises if p.record.subject == column
    }  # the newest per exposure
    found = [held.get(tuple(sorted(e))) for e in exposures]
    if any(p is None for p in found):
        return None
    chosen = [p for p in found if p is not None]
    if len({p.record.value for p in chosen}) != 1:
        return None
    return as_answer(max(chosen, key=lambda p: p.settled_at))


def earlier_timing(ctx: RunContext) -> dict[str, EarlierAnswer]:
    """The researcher's earlier word on the order of each column on this file, to show beside a
    question: an answer given earlier in this run, else the newest order they settled in an
    earlier run, whatever exposure it was about. Whether it settles the question is decided
    elsewhere: an earlier run's order only for its own exposure (``settled_for``). Empty on a
    first run or without views."""
    carried = {p.record.subject: as_answer(p) for p in settled_orders(ctx)}
    return carried | earlier_answers_of(ctx, TIMING)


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


def where_of(ws: Workspace, record: Decision) -> str:
    """Where the researcher gave the record they gave in an earlier run, in words: earlier in
    this run, or in an earlier run of the project."""
    run = carried_from(record) or ""
    views = load_views(ws.ctx)
    if views is not None and run == views.run_id:
        return "earlier in this run"
    return f"in an earlier run on this same file (run {run[:8]})"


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
    for h in hypotheses_of(ws):
        found = researcher_answer(ledger.records(ws), MARGIN, h["id"])
        if found is None or found.value is None or carried_from(found) is None:
            continue
        # the value as the researcher typed it, with its unit when code converted it
        said = margin_said(ws, h["id"]) or f"{found.value:g}"
        lines.append(
            f"- smallest effect that matters for {h['id']}: {said}, your answer "
            f"{where_of(ws, found)} to the same question on this file"
        )
    if not lines:
        return []
    return [
        "Your earlier answers this plan uses (you were not asked again):",
        *lines,
        "To change one, answer no and say which: the question is put to you again.",
    ]
