"""The two researcher gates (light mode): check the data card, then choose a question.

A gate checks that a choice is traceable to the files; it never judges the science.
"""

from __future__ import annotations

from typing import Any

from logos_contract import GateAnswer, GateOption
from logos_engine import RunContext

from logos_dataset.steps import describe, propose

GATE_CARD = "data_card_review"
GATE_QUESTION = "question_choice"
REWRITE = "rewrite"
CARD_PROMPT = (
    "Check the data card: labels, measurement levels, missing codes and roles. "
    "Approve, or comment and the engine revises it."
)
REWRITE_LABEL = "None of these: send back with a note"
NO_PASS_LABEL = "None of these: no revision is left; continue with Q1 and record the note"


def card_payload(ctx: RunContext) -> tuple[str, list[str]]:
    return CARD_PROMPT, [describe.CARD_MD, describe.CARD]


def _comment_text(answer: GateAnswer) -> str:
    if answer.text:
        return answer.text
    return "\n".join(" ".join(x for x in (f.issue, f.suggestion) if x) for f in answer.findings)


def card_apply(ctx: RunContext, answer: GateAnswer) -> str | None:
    """Approve continues. A comment, or an approval that carries edits, revises the card."""
    edits = answer.params.get("edits")
    if answer.action == "approve" and not edits:
        return None
    ctx.write(
        describe.FEEDBACK,
        {"attempt": ctx.attempt, "edits": edits or [], "text": _comment_text(answer)},
    )
    return describe.STEP


def _questions(ctx: RunContext) -> dict[str, Any]:
    return ctx.read_json(propose.STEP, propose.QUESTIONS)


def _line(q: dict[str, Any]) -> str:
    variables = f"  outcome: {', '.join(q['outcome'])}; predictors: {', '.join(q['predictors'])}"
    if q.get("covariates"):
        variables += f"; covariates: {', '.join(q['covariates'])}"
    lines = [f"{q['id']} ({q['family']}, {q.get('n_complete')} complete rows): {q['text']}"]
    return "\n".join([*lines, variables, *(f"  concern: {c}" for c in q.get("concerns", []))])


def question_payload(ctx: RunContext) -> tuple[str, list[GateOption]]:
    doc = _questions(ctx)
    objective = doc.get("objective") or "No objective was given"
    prompt = "\n".join([f"Objective: {objective}", "", *(_line(q) for q in doc["questions"])])
    options = [
        GateOption(option_id=q["id"], label=f"{q['id']}: {q['text']}") for q in doc["questions"]
    ]
    # Audit of live6: past the last pass the runner went forward with Q1 and the note was lost.
    if ctx.passes_left(propose.STEP):
        options.append(GateOption(option_id=REWRITE, label=REWRITE_LABEL))
    elif len(options) < 2:  # a question gate needs two options
        options.append(GateOption(option_id=REWRITE, label=NO_PASS_LABEL))
    return prompt, options


def question_apply(ctx: RunContext, answer: GateAnswer) -> str | None:
    if answer.option_id == REWRITE and ctx.passes_left(propose.STEP):
        ctx.write(propose.FEEDBACK, {"attempt": ctx.attempt, "text": answer.text or ""})
        return propose.STEP
    if answer.option_id == REWRITE:
        ctx.emit(
            "dataset.assumption",
            {"gate": GATE_QUESTION, "note": answer.text or ""},
            summary="No revision left: continued with Q1; the researcher's note is recorded",
        )
    ids = [q["id"] for q in _questions(ctx)["questions"]]
    chosen = answer.option_id if answer.option_id in ids else ids[0]
    # A note typed with "None of these" is not a refined objective.
    typed = "" if answer.option_id == REWRITE else answer.text or ""
    ctx.write(propose.CHOICE, {"question_id": chosen, "text": typed})
    return None
