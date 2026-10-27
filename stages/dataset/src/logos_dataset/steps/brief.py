"""``brief``: tie the objective to one question and publish ``brief.json`` with the data card.

The brief names the data card by the SHA-256 of the exact ``data_card.json`` bytes this step
publishes, so a later stage can check it read the card the brief was written for.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

from logos_contract.artifacts import AccessRecord, DataCard, DatasetBrief, Objective, Question
from logos_engine import RunContext, StepResult

from logos_dataset.card import render_markdown
from logos_dataset.case import objective_of, read_case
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
        f"brief: the objective typed at the gate has {len(typed)} characters; "
        f"it was cut to {len(cut.rstrip())}"
    )
    return cut.rstrip(), gap


def objective_for(
    researcher: str | None, typed: str, question: dict[str, Any], unmeasured: list[str]
) -> Objective:
    if typed:
        text, source = typed, "researcher_refined"
    elif researcher:
        text, source = researcher, "researcher"
    else:
        text, source = question["text"], "proposed"
    if len(text) < MIN_OBJECTIVE:
        text, source = question["text"], "proposed"
    return Objective(text=text, source=source, question_id=question["id"], unmeasured=unmeasured)


def _bytes(value: Any) -> bytes:
    return (json.dumps(to_jsonable(value), ensure_ascii=False, indent=2) + "\n").encode("utf-8")


def _concerns(question: Question) -> list[str]:
    return list((question.model_extra or {}).get("concerns", []))


def render_brief(brief: DatasetBrief, card: DataCard) -> str:
    chosen = brief.question
    lines = ["# Research brief", "", "## Objective", "", brief.objective.text, ""]
    lines += [f"Source: {brief.objective.source}"]
    if brief.domains:
        lines += [f"Domains: {', '.join(brief.domains)}"]
    if chosen:
        lines += ["", f"## Chosen question {chosen.id}", "", chosen.text, ""]
        for role, names in (
            ("Outcome", chosen.outcome),
            ("Predictors", chosen.predictors),
            ("Covariates", chosen.covariates),
        ):
            for name in names:
                v = card.variable(name)
                label = f" - {v.label}" if v and v.label else ""
                measure = f" ({v.measure})" if v else ""
                lines.append(f"- {role}: {name}{label}{measure}")
        lines += ["", f"Complete rows: {chosen.n_complete}"]
    lines += ["", "## Other questions", ""]
    lines += [
        f"- {q.id} ({q.family}): {q.text}"
        for q in brief.questions
        if q.id != brief.objective.question_id
    ] or ["- none"]
    lines += ["", "## Not measured by any variable", ""]
    lines += [f"- {u}" for u in brief.objective.unmeasured] or ["- none"]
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
    card = DataCard.model_validate(ctx.read_json(describe.STEP, describe.CARD))
    doc = ctx.read_json(propose.STEP, propose.QUESTIONS)
    report = (
        ctx.read_json(explore.STEP, explore.EXPLORE)
        if ctx.exists(explore.STEP, explore.EXPLORE)
        else {}
    )
    question, typed = choose(ctx, doc["questions"])
    typed, typed_gap = clean_typed(typed)
    card.gaps.extend(g for g in [*report.get("gaps", []), typed_gap] if g and g not in card.gaps)
    for record in [*report.get("access", []), *doc.get("access", [])]:
        access = AccessRecord.model_validate(record)
        if access not in card.access:
            card.access.append(access)
    card_bytes = _bytes(card.model_dump(mode="json"))
    brief = DatasetBrief(
        data_card_sha256=hashlib.sha256(card_bytes).hexdigest(),
        objective=objective_for(
            objective_of(case),
            typed,
            question,
            doc.get("unmeasured", []),
        ),
        questions=[Question.model_validate(q) for q in doc["questions"]],
        domains=list(case.domains),
    )
    return StepResult(
        outputs={
            # the card is published again here, so the last pass holds the bytes the sha names
            describe.CARD: card_bytes,
            describe.CARD_MD: render_markdown(card),
            BRIEF: _bytes(brief.model_dump(mode="json")),
            BRIEF_MD: render_brief(brief, card),
        }
    )
