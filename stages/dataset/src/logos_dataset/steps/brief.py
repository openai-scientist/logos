"""``brief``: record the chosen question and publish ``brief.json`` with the data card.

Only a run that explores the dataset has questions to choose from; any other run republishes the
data card and its Markdown and writes no brief. The brief names the data card by the SHA-256 of
the exact ``data_card.json`` bytes this step publishes, so a later stage can check it read the
card the brief was written for.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

from logos_contract.artifacts import AccessRecord, Chosen, DataCard, DatasetBrief, Question
from logos_contract.case import IntentKind
from logos_engine import RunContext, StepResult

from logos_dataset.card import render_markdown
from logos_dataset.case import read_case
from logos_dataset.jsonsafe import to_jsonable
from logos_dataset.steps import describe, explore, propose

BRIEF = "brief.json"
BRIEF_MD = "brief.md"
MIN_OBJECTIVE = 12
MAX_OBJECTIVE = 2000


def choose(ctx: RunContext, questions: list[dict[str, Any]]) -> tuple[dict[str, Any], str]:
    """The chosen question and the text typed at the gate. Without a gate: Q1, a rule of order."""
    if ctx.exists(propose.STEP, propose.CHOICE):
        choice = ctx.read_json(propose.STEP, propose.CHOICE)
        found = next((q for q in questions if q["id"] == choice.get("question_id")), None)
        if found:
            return found, str(choice.get("text") or "").strip()
    return questions[0], ""


def clean_typed(typed: str) -> tuple[str, str | None]:
    """The gate text to use and a gap. Text under ``MIN_OBJECTIVE`` characters is ignored; text over
    ``MAX_OBJECTIVE`` is cut at a word boundary."""
    typed = typed.strip()
    if len(typed) < MIN_OBJECTIVE:
        return "", None
    if len(typed) <= MAX_OBJECTIVE:
        return typed, None
    cut = typed[:MAX_OBJECTIVE]
    if not typed[MAX_OBJECTIVE].isspace() and any(c.isspace() for c in cut):
        cut = cut.rsplit(None, 1)[0]
    gap = (
        f"brief: the question text typed at the gate has {len(typed)} characters; "
        f"it was cut to {len(cut.rstrip())}"
    )
    return cut.rstrip(), gap


def chosen_of(typed: str, question: dict[str, Any]) -> Chosen:
    """The researcher's typed refinement when there is one, else the proposed question text."""
    if typed:
        return Chosen(question_id=question["id"], text=typed, source="researcher_refined")
    return Chosen(question_id=question["id"], text=question["text"], source="proposed")


def _bytes(value: Any) -> bytes:
    return (json.dumps(to_jsonable(value), ensure_ascii=False, indent=2) + "\n").encode("utf-8")


def _concerns(question: Question) -> list[str]:
    return list((question.model_extra or {}).get("concerns", []))


def render_brief(brief: DatasetBrief, card: DataCard) -> str:
    lines = ["# Research brief", ""]
    if brief.domains:
        lines += [f"Domains: {', '.join(brief.domains)}", ""]
    question = brief.question
    if brief.chosen and question:
        lines += [f"## Chosen question {question.id}", "", brief.chosen.text, ""]
        lines += [f"Source: {brief.chosen.source}"]
        for name in question.variables:
            v = card.variable(name)
            label = f" - {v.label}" if v and v.label else ""
            measure = f" ({v.measure})" if v else ""
            lines.append(f"- {name}{label}{measure}")
        lines += ["", f"Complete rows: {question.n_complete}"]
    lines += ["", "## Other questions", ""]
    lines += [
        f"- {q.id}: {q.text} ({', '.join(q.variables)})"
        for q in brief.questions
        if brief.chosen is None or q.id != brief.chosen.question_id
    ] or ["- none"]
    lines += ["", "## Concerns", ""]
    found = [f"- {q.id}: {c}" for q in brief.questions for c in _concerns(q)]
    lines += found or ["- none"]
    lines += ["", "## Access before the plan", ""]
    lines += [
        f"- {a.actor} saw {'no' if a.rows == 'none' else a.rows} rows: {a.what}"
        for a in card.access
    ] or ["- none"]
    return "\n".join(lines) + "\n"


def run(ctx: RunContext) -> StepResult:
    case = read_case(ctx)
    exploring = case.intent.kind == IntentKind.explore_dataset
    card = DataCard.model_validate(ctx.read_json(describe.STEP, describe.CARD))
    doc = ctx.read_json(propose.STEP, propose.QUESTIONS) if exploring else {}
    report = (
        ctx.read_json(explore.STEP, explore.EXPLORE)
        if ctx.exists(explore.STEP, explore.EXPLORE)
        else {}
    )
    question, typed = choose(ctx, doc["questions"]) if exploring else ({}, "")
    typed, typed_gap = clean_typed(typed)
    card.gaps.extend(g for g in [*report.get("gaps", []), typed_gap] if g and g not in card.gaps)
    for record in [*report.get("access", []), *doc.get("access", [])]:
        access = AccessRecord.model_validate(record)
        if access not in card.access:
            card.access.append(access)
    card_bytes = _bytes(card.model_dump(mode="json"))
    outputs: dict[str, Any] = {
        # the card is published again here, so the last pass holds the bytes the sha names
        describe.CARD: card_bytes,
        describe.CARD_MD: render_markdown(card),
    }
    if exploring:
        brief = DatasetBrief(
            data_card_sha256=hashlib.sha256(card_bytes).hexdigest(),
            questions=[Question.model_validate(q) for q in doc["questions"]],
            chosen=chosen_of(typed, question),
            domains=list(case.domains),
        )
        outputs[BRIEF] = _bytes(brief.model_dump(mode="json"))
        outputs[BRIEF_MD] = render_brief(brief, card)
    return StepResult(outputs=outputs)
