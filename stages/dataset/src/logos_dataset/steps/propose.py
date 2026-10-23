"""``propose``: research questions written in exact variable names of the data card.

Code rejects only broken provenance or shape (unknown name, outcome among predictors, bad id or
family). Anything else about the content becomes a ``concerns`` list on the question. Code counts
the complete cases; a model never writes a number.
"""

from __future__ import annotations

import json
import re
from io import BytesIO
from typing import Any

import numpy as np
import pandas as pd
from logos_contract.artifacts import AccessRecord, DataCard, Question
from logos_contract.case import ResearchCase
from logos_engine import Finish, RunContext, StepError, StepResult, run_call_blocking
from pydantic import BaseModel, Field

from logos_dataset.ask import (
    REPAIRS,
    SUBMIT,
    keep,
    kept,
    obj,
    repair_errors,
    repair_problems,
    strings,
)
from logos_dataset.case import objective_of, read_case
from logos_dataset.jsonsafe import to_jsonable
from logos_dataset.profiling import is_merged, settled_mask, valid_mask
from logos_dataset.prompts import load, render, with_lead_feedback
from logos_dataset.reading import Loaded
from logos_dataset.steps.describe import CARD
from logos_dataset.steps.explore import EXPLORE, propose_text
from logos_dataset.steps.explore import STEP as EXPLORE_STEP
from logos_dataset.steps.ingest import INGEST, TABLE

STEP = "propose"
QUESTIONS = "questions.json"
FEEDBACK = "feedback.json"  # written by the gate after this step; read by the rerun
CHOICE = "choice.json"  # written by the gate: the chosen question and the typed text
FAMILIES = ("difference", "association", "prediction")
MIN_TEXT = 12
LEVELS = (2, 10)
_LEVELS_SHOWN = 12
_ACCESS = AccessRecord(
    actor="code", what="complete-case counts of proposed questions", rows="all"
).model_dump(mode="json")


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, allow_nan=False)


def variable_view(v: Any) -> dict[str, Any]:
    levels = [x for x in v.values if not x.missing and not is_merged(x.value)]
    view = {
        "name": v.name,
        "label": v.label,
        "concept": v.concept,
        "description": v.description,
        "type": v.type,
        "measure": v.measure,
        "kind": v.kind,
        "role": v.role,
        "flags": v.flags,
        "n_valid": v.summary.n_valid,
        "n_missing": v.summary.n_missing,
        "n_levels": len(levels) if v.kind != "free_text" else None,
        "levels": [f"{x.value}={x.label}" if x.label else x.value for x in levels[:_LEVELS_SHOWN]],
    }
    return {k: x for k, x in view.items() if x not in (None, [], {})}


# -- checks: traceability and shape ------------------------------------------------------


def _name_list(question: dict[str, Any], key: str, required: bool) -> tuple[list[str], str | None]:
    value = question.get(key) if required else question.get(key, [])
    if not isinstance(value, list) or not all(isinstance(x, str) for x in value):
        return [], f"{key} must be a list of variable names"
    if required and not value:
        return [], f"{key} must name at least one variable"
    return value, None


def check_question(card: DataCard, question: Any, seen_ids: set[str]) -> list[str]:
    """Why a question breaks provenance or shape; ``[]`` when it is traceable."""
    if not isinstance(question, dict):
        return ["a question must be an object"]
    errors = []
    qid = question.get("id")
    if not isinstance(qid, str) or not qid.strip():
        errors.append("id must be text such as Q1")
    elif qid in seen_ids:
        errors.append(f"id {qid} is used twice")
    text = question.get("text")
    if not isinstance(text, str) or len(text.strip()) < MIN_TEXT:
        errors.append(f"text must have at least {MIN_TEXT} characters")
    if question.get("family") not in FAMILIES:
        errors.append(f"family must be one of {list(FAMILIES)}")
    lists = {}
    for key, required in (("outcome", True), ("predictors", True), ("covariates", False)):
        lists[key], problem = _name_list(question, key, required)
        if problem:
            errors.append(problem)
    every = dict.fromkeys(n for names in lists.values() for n in names)
    if unknown := [n for n in every if not card.variable(n)]:
        errors.append(f"not variables of the data card: {unknown}")
    if both := sorted(set(lists["outcome"]) & set(lists["predictors"])):
        errors.append(f"outcome and predictors share {both}")
    return errors


def family_concerns(card: DataCard, question: Question) -> list[str]:
    """Family fit by measurement level: the same rules the prompt states. Content, not rejection."""
    if question.family != "difference":
        return []
    found = []
    for name in question.outcome:
        v = card.variable(name)
        if v and v.measure == "nominal":
            found.append(
                f"{name} is nominal; a difference question needs a scale or ordinal outcome"
            )
    for name in question.predictors:
        v = card.variable(name)
        if v is None:
            continue
        levels = len([x for x in v.values if not x.missing and not is_merged(x.value)])
        if v.measure == "scale" or not LEVELS[0] <= levels <= LEVELS[1]:
            found.append(
                f"{name} is {v.measure} with {levels} listed levels; a difference question needs "
                f"a nominal or ordinal predictor with {LEVELS[0]} to {LEVELS[1]} listed levels"
            )
    return found


def concerns(card: DataCard, question: Question) -> list[str]:
    found = []
    for name in question.variables:
        found.extend(card.concerns(name, as_outcome=name in question.outcome))
    if not (question.rationale or "").strip():
        found.append("no rationale says how the question serves the researcher's intent")
    return list(dict.fromkeys([*found, *family_concerns(card, question)]))


# -- model call --------------------------------------------------------------------------


def plain_text(card: DataCard, text: str) -> str:
    """The question in words: each variable name in it becomes the variable's concept.

    Live: a question read "How strongly are YearsCode and WorkExp associated?"; the hypothesis
    stage searched the literature for the column names and found nothing on topic. Names stay
    in outcome, predictors and covariates. A concept that several variables share (16
    ``JobSatPoints_*`` are all "job satisfaction factors") would make them one; those names stay.
    One pass, so an inserted concept is never rewritten again."""
    counts: dict[str, int] = {}
    for v in card.variables:
        if v.concept:
            counts[v.concept] = counts.get(v.concept, 0) + 1
    words = {v.name: v.concept for v in card.variables if v.concept and counts[v.concept] == 1}
    if not words:
        return text
    names = sorted(words, key=len, reverse=True)
    pattern = rf"(?<!\w)(?:{'|'.join(re.escape(n) for n in names)})(?!\w)"
    return re.sub(pattern, lambda m: words[m.group(0)], text)


def _build(card: DataCard, raw: dict[str, Any]) -> dict[str, Any]:
    item = {k: x for k, x in raw.items() if k not in ("n_complete", "source", "concerns")}
    item["covariates"] = raw.get("covariates") or []
    item["text"] = plain_text(card, raw["text"].strip())
    item["matches_objective"] = bool(raw.get("matches_objective"))
    return item


QUESTIONS_SCHEMA = obj(
    {
        "questions": {
            "type": "array",
            "items": obj(
                {
                    "id": {"type": "string"},
                    "text": {"type": "string"},
                    "family": {
                        "type": "string",
                        "enum": ["difference", "association", "prediction"],
                    },
                    "outcome": strings("exact variable names"),
                    "predictors": strings("exact variable names"),
                    "covariates": strings("exact variable names"),
                    "rationale": {"type": "string"},
                    "matches_objective": {"type": "boolean"},
                },
                ["id", "text", "family", "outcome", "predictors"],
            ),
        },
        "unmeasured": strings("concepts of the objective no variable measures"),
    },
    ["questions"],
)


class QuestionsAnswer(BaseModel):
    """An accepted answer; a replay skips the check, so the built questions are here."""

    reply: dict[str, Any]
    questions: list[dict[str, Any]] = Field(default_factory=list)
    unmeasured: list[str] = Field(default_factory=list)


def _same_text(text: str) -> str:
    return " ".join(text.split()).casefold()


def _merge_earlier(
    accepted: list[dict[str, Any]], earlier: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """The last try's questions, then each earlier question it does not already hold (same text,
    ignoring case and spacing). An earlier question whose id the last try gave to another question
    gets the next free id (``Q<n>``)."""
    merged = list(accepted)
    texts = {_same_text(q["text"]) for q in merged}
    taken = {q["id"] for q in merged}
    for question in earlier:
        if _same_text(question["text"]) in texts:
            continue
        if question["id"] in taken:
            number = 1
            while f"Q{number}" in taken:
                number += 1
            question = {**question, "id": f"Q{number}"}
        texts.add(_same_text(question["text"]))
        taken.add(question["id"])
        merged.append(question)
    return merged


def _questions_check(card: DataCard, repair: str):
    """A try before the last is rejected when any question breaks provenance or shape, and its
    traceable questions are kept; the last try adds those it does not hold to its own."""

    def validate(args: dict[str, Any], trace: Any) -> tuple[QuestionsAnswer | None, list[str]]:
        accepted: list[dict[str, Any]] = []
        invalid: dict[str, list[str]] = {}
        items = args.get("questions")
        if not isinstance(items, list):
            invalid["reply"] = ["the reply has no list 'questions'"]
        else:
            for position, item in enumerate(items, 1):
                taken = {q["id"] for q in accepted}
                if errors := check_question(card, item, taken):
                    named = isinstance(item, dict) and item.get("id")
                    invalid[str(item["id"]) if named else f"#{position}"] = errors
                else:
                    accepted.append(_build(card, item))
        if invalid and not trace.final:
            keep(trace, {q["id"]: q for q in accepted})
            return None, repair_problems(repair, invalid)
        questions = _merge_earlier(accepted, list(kept(trace).values()))
        return QuestionsAnswer(
            reply=args, questions=questions, unmeasured=_strings(args.get("unmeasured"))
        ), []

    return validate


def _context_text(case: ResearchCase) -> str:
    """The case context, then the researcher's clarifications when there are any."""
    parts = [case.context.strip()] if case.context.strip() else []
    if case.clarifications:
        answers = " ".join(f"Q: {c.question} A: {c.answer}" for c in case.clarifications)
        parts.append(f"Researcher's clarifications: {answers}")
    return "\n".join(parts) or "none"


def ask_questions(
    ctx: RunContext,
    card: DataCard,
    case: ResearchCase,
    notes: str,
    exploration: str = "none",
) -> tuple[list[dict[str, Any]], list[str], dict[str, Any]]:
    """Valid questions (still in the model's order), the unmeasured concepts and a log."""
    template = load("propose")
    objective = objective_of(case)
    max_questions = ctx.settings.max_questions
    user = render(
        template["user"],
        objective=objective or "No objective was given",
        domains=_json(case.domains),
        intent_kind=case.intent.kind.value,
        intent_text=case.intent.text,
        context=_context_text(case),
        notes=notes or "none",
        exploration=exploration,
        variables=_json([variable_view(v) for v in card.variables]),
    )
    result = run_call_blocking(
        ctx,
        "propose",
        role="stage",
        system=render(template["system"], max_questions=max_questions),
        task=user,
        finish=Finish(
            QuestionsAnswer,
            lambda output, trace: [],
            validate=_questions_check(card, template["repair"]),
            parameters=QUESTIONS_SCHEMA,
        ),
        repairs=REPAIRS,
        finish_name=SUBMIT,
        llm=ctx.llm("stage"),
    )
    earlier = list(kept(result.trace).values())  # a rejected try's questions, if the call stopped
    if result.stopped == "error" and not earlier:
        raise StepError(
            "LLM_ERROR", f"The model call for research questions failed: {result.reason}"
        ) from result.error
    log: dict[str, Any] = {
        "replies": [],
        "errors": [],
        "repairs": [e for problems in result.trace.rejections if (e := repair_errors(problems))],
    }
    answer = result.output
    if answer is None:
        log["errors"].append(result.reason)
        return earlier[:max_questions], [], log
    log["replies"].append(answer.reply)
    return answer.questions[:max_questions], answer.unmeasured, log


def _strings(value: Any) -> list[str]:
    return (
        [x.strip() for x in value if isinstance(x, str) and x.strip()]
        if isinstance(value, list)
        else []
    )


# -- code: counts and order --------------------------------------------------------------


def complete_cases(ctx: RunContext, card: DataCard, questions: list[Question]) -> list[int]:
    """Rows valid on every variable of each question, over all rows."""
    frame = pd.read_parquet(BytesIO(ctx.read_bytes("ingest", TABLE)))
    loaded = Loaded.from_report(frame, ctx.read_json("ingest", INGEST))
    index = {v.name: i for i, v in enumerate(card.variables)}
    masks: dict[str, np.ndarray] = {}  # each column is parsed once per step
    counts = []
    for question in questions:
        everyone = np.ones(len(frame), dtype=bool)
        for name in question.variables:
            if name not in masks:
                column = frame.iloc[:, index[name]]
                masks[name] = settled_mask(
                    column, card.variable(name), valid_mask(column, name, loaded, ctx.settings)
                ).to_numpy()
            everyone &= masks[name]
        counts.append(int(everyone.sum()))
    return counts


def run(ctx: RunContext) -> StepResult:
    card = DataCard.model_validate(ctx.read_json("describe", CARD))
    case = read_case(ctx)
    objective = objective_of(case)
    notes = ""
    if ctx.exists(STEP, FEEDBACK):
        doc = ctx.read_json(STEP, FEEDBACK)
        notes = str(doc.get("text") or "") if doc.get("attempt") == ctx.attempt - 1 else ""
    exploration = "none"
    if ctx.exists(EXPLORE_STEP, EXPLORE):
        exploration = propose_text(ctx.read_json(EXPLORE_STEP, EXPLORE))
    accepted, unmeasured, log = ask_questions(
        ctx, card, case, with_lead_feedback(notes, ctx), exploration
    )
    if not accepted:
        raise StepError(
            "VALIDATION_ERROR", "No research question could be written in variables of this dataset"
        )
    questions = [Question.model_validate(q) for q in accepted]
    for question, n in zip(questions, complete_cases(ctx, card, questions), strict=True):
        question.n_complete = n
    rows = [
        {
            "question": q,
            "concerns": concerns(card, q),
            "matches": bool(accepted[i].get("matches_objective")) and objective is not None,
        }
        for i, q in enumerate(questions)
    ]
    rows.sort(
        key=lambda r: (not r["matches"], len(r["concerns"]), -(r["question"].n_complete or 0))
    )
    final = []
    for number, row in enumerate(rows, 1):
        body = row["question"].model_dump(mode="json")
        body.pop("matches_objective", None)  # the model's answer counts only with an objective
        body.update(
            id=f"Q{number}",
            concerns=row["concerns"],
            **({"matches_objective": row["matches"]} if objective is not None else {}),
        )
        final.append(Question.model_validate(body).model_dump(mode="json"))
    return StepResult(
        outputs={
            QUESTIONS: to_jsonable(
                {
                    "objective": objective,
                    "questions": final,
                    "unmeasured": unmeasured if objective is not None else [],
                    "access": [_ACCESS],
                    "log": log,
                }
            )
        }
    )
