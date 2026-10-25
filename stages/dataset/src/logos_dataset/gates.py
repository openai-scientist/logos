"""The researcher gates (light mode): choose a public dataset, check the data card, then choose a
question.

A gate checks that a choice is traceable to the files; it never judges the science.
"""

from __future__ import annotations

import re
from typing import Any

from logos_contract import GateAnswer, GateOption
from logos_contract.artifacts.discovery import Candidate
from logos_engine import RunContext

from logos_dataset.steps import describe, discover, propose

GATE_DATASET = "dataset_choice"
GATE_CARD = "data_card_review"
GATE_QUESTION = "question_choice"
REWRITE = "rewrite"
SEARCH_AGAIN = "search_again"
NONE = "none"
SEARCH_AGAIN_LABEL = "None of these: search again with a note"
NONE_LABEL = "None of these: stop here, I will upload my own dataset"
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
    variables = f"  variables: {', '.join(q['variables'])}"
    lines = [f"{q['id']} ({q.get('n_complete')} complete rows): {q['text']}"]
    return "\n".join([*lines, variables, *(f"  concern: {c}" for c in q.get("concerns", []))])


def question_payload(ctx: RunContext) -> tuple[str, list[GateOption]]:
    doc = _questions(ctx)
    objective = doc.get("objective") or "No objective was given"
    prompt = "\n".join([f"Objective: {objective}", "", *(_line(q) for q in doc["questions"])])
    options = [
        GateOption(option_id=q["id"], label=f"{q['id']}: {q['text']}") for q in doc["questions"]
    ]
    # Past the last pass the runner went forward with the default and the note was lost.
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


def _license(candidate: Candidate) -> str:
    return candidate.license or "license unknown"


def _coverage(candidate: Candidate, concepts: int) -> str:
    if candidate.coverage is None:
        return "no column list"
    found = sum(column is not None for column in candidate.concept_columns.values())
    return f"{found}/{concepts}"


def _first_sentence(text: str) -> str:
    return re.split(r"(?<=[.!?])\s+", " ".join(text.split()), maxsplit=1)[0]


def dataset_needed(ctx: RunContext) -> bool:
    """The gate opens when the search found something to choose or can run again."""
    if not discover.has_candidates(ctx):
        return False
    return bool(discover.open_candidates(ctx)) or ctx.passes_left(discover.STEP) > 0


def _candidate_line(candidate: Candidate, concepts: int) -> str:
    line = (
        f"{candidate.candidate_id}: {candidate.title} ({candidate.repository}); "
        f"access {candidate.access}; {_license(candidate)}; "
        f"coverage {_coverage(candidate, concepts)}; {_first_sentence(candidate.why)}"
    )
    if not discover.is_open(candidate):
        line += f" (needs access: {candidate.access_note or 'not stated'})"
    return line


def dataset_payload(ctx: RunContext) -> tuple[str, list[GateOption]]:
    found = discover.read_candidates(ctx)
    concepts = len(found.brief.concepts)
    lines = [_candidate_line(c, concepts) for c in found.candidates]
    prompt = "\n".join(
        ["Choose a public dataset for this run.", "", *(lines or ["No candidate was found."])]
    )
    options = [
        GateOption(
            option_id=c.candidate_id,
            label=f"{c.candidate_id}: {c.title} ({c.repository}, {_license(c)}, "
            f"coverage {_coverage(c, concepts)})",
        )
        for c in found.candidates
        if discover.is_open(c)
    ]
    if ctx.passes_left(discover.STEP):
        options.append(GateOption(option_id=SEARCH_AGAIN, label=SEARCH_AGAIN_LABEL))
    options.append(GateOption(option_id=NONE, label=NONE_LABEL))
    return prompt, options


def dataset_apply(ctx: RunContext, answer: GateAnswer) -> str | None:
    if answer.option_id == SEARCH_AGAIN and ctx.passes_left(discover.STEP):
        ctx.write(discover.FEEDBACK, {"attempt": ctx.attempt, "text": answer.text or ""})
        return discover.STEP
    ids = [c.candidate_id for c in discover.open_candidates(ctx)]
    if answer.option_id not in ids:
        raise discover.no_dataset()
    ctx.write(discover.CHOICE, {"candidate_id": answer.option_id})
    return None
