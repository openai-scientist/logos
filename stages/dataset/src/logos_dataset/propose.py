"""``propose``: research questions written in exact variable names of the data card.

Code rejects broken provenance or shape (unknown name, bad id or text) and a question on an
identifier, free-text or possible-PII variable. Anything else about the content becomes a
``concerns`` list on the question. Code counts the complete cases; a model
never writes a number.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from logos_contract.artifacts import DataCard, Question
from logos_contract.case import ResearchCase
from logos_engine import Finish, RunContext, StepError
from logos_engine.framing import frame, nonce_for
from logos_engine.harness.calls import CallSpec, call_blocking
from logos_engine.harness.tool_rules import ToolRule, violations
from logos_tables.profiling import is_merged
from pydantic import BaseModel, Field

from logos_dataset.ask import (
    REPAIRS,
    SUBMIT,
    drop_empty,
    keep,
    kept,
    obj,
    prompt_json,
    repair_errors,
    repair_problems,
    strings,
)
from logos_dataset.case import objective_of
from logos_dataset.prompts import load, render
from logos_dataset.workspace import row_counts_shown

MIN_TEXT = 12
_LEVELS_SHOWN = 12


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
    return drop_empty(view)


# -- checks: traceability and shape ------------------------------------------------------


@dataclass(frozen=True)
class Proposed:
    """What a rule of a proposed question checks: the card, the question a model sent and the ids
    the questions before it took."""

    card: DataCard
    question: dict[str, Any]
    seen_ids: set[str]


def _id(p: Proposed) -> str | None:
    qid = p.question.get("id")
    if not isinstance(qid, str) or not qid.strip():
        return "id must be text such as Q1"
    return f"id {qid} is used twice" if qid in p.seen_ids else None


def _text(p: Proposed) -> str | None:
    text = p.question.get("text")
    if not isinstance(text, str) or len(text.strip()) < MIN_TEXT:
        return f"text must have at least {MIN_TEXT} characters"
    return None


def _names(p: Proposed) -> list[str] | None:
    """The names of the question, once each, when they are a list of variables of the card."""
    found = p.question.get("variables")
    if not isinstance(found, list) or not all(isinstance(x, str) for x in found) or not found:
        return None
    names = list(dict.fromkeys(found))
    return names if all(p.card.variable(n) for n in names) else None


def _known(p: Proposed) -> str | None:
    names = p.question.get("variables")
    if not isinstance(names, list) or not all(isinstance(x, str) for x in names):
        return "variables must be a list of variable names"
    if not names:
        return "variables must name at least one variable"
    if unknown := [n for n in dict.fromkeys(names) if not p.card.variable(n)]:
        return f"not variables of the data card: {unknown}"
    return None


def _allowed(p: Proposed) -> str | None:
    names = _names(p)  # a list that is not one of known names is judged by the rule before
    if names and (barred := [n for n in names if _barred(p.card.variable(n))]):
        return f"identifier, free-text or possible-PII variables cannot be used: {barred}"
    return None


#: The hard rules of a proposed question: the prompt prints them and the same list checks each one.
RULES = (
    ToolRule("ids are Q1, Q2, ... each used once.", _id, "give each question its own id"),
    ToolRule(f"Each text has at least {MIN_TEXT} characters.", _text, "write the question in full"),
    ToolRule(
        "Use exact variable names from the list in variables: every variable the question is "
        "about.",
        _known,
        "name variables of the list, as written",
    ),
    ToolRule(
        "Never use identifier, free-text or possible-PII variables.",
        _allowed,
        "ask about other variables",
    ),
)
#: The call that proposes questions. With no valid question and nothing an earlier try gave, the
#: step ends with a clear error: a run that explores has nothing else to go on.
CALL = CallSpec("propose", RULES, "the questions an earlier try gave stand; with none, it fails")


def check_question(card: DataCard, question: Any, seen_ids: set[str]) -> list[str]:
    """Why a question breaks provenance or shape; ``[]`` when it is traceable."""
    if not isinstance(question, dict):
        return ["a question must be an object"]
    return [problem for _, problem in violations(RULES, Proposed(card, question, seen_ids))]


def _barred(v: Any) -> bool:
    return v.kind in ("identifier", "free_text") or "possible_pii" in v.flags


def concerns(card: DataCard, question: Question) -> list[str]:
    found = []
    for name in question.variables:
        found.extend(card.concerns(name))
    if not (question.rationale or "").strip():
        found.append("no rationale says how the question serves the researcher's intent")
    return list(dict.fromkeys(found))


# -- model call --------------------------------------------------------------------------


_SHORTEST_NAME = 3


def _common_word(name: str) -> bool:
    return len(name.strip()) < _SHORTEST_NAME and name.strip().isalpha()


def plain_text(card: DataCard, text: str) -> str:
    """The question in words: each variable name in it becomes the variable's concept.

    A later stage searches the literature with the question's words, and a column name finds
    nothing there. Names stay in ``variables``. A concept that several variables share (columns
    that are all "job satisfaction factors") would make them one; those names stay. A name of one
    or two letters (a, id) is a common word of a sentence and stays too. One pass, so an inserted
    concept is never rewritten again."""
    counts: dict[str, int] = {}
    for v in card.variables:
        if v.concept:
            counts[v.concept] = counts.get(v.concept, 0) + 1
    words = {
        v.name: v.concept
        for v in card.variables
        if v.concept and counts[v.concept] == 1 and not _common_word(v.name)
    }
    if not words:
        return text
    names = sorted(words, key=len, reverse=True)
    pattern = rf"(?<!\w)(?:{'|'.join(re.escape(n) for n in names)})(?!\w)"
    return re.sub(pattern, lambda m: words[m.group(0)], text)


def _build(card: DataCard, raw: dict[str, Any]) -> dict[str, Any]:
    item = {k: x for k, x in raw.items() if k not in ("n_complete", "source", "concerns")}
    plain = plain_text(card, raw["text"].strip())
    # a concept shorter than its name must not push the text under the chosen-question minimum
    item["text"] = plain if len(plain) >= MIN_TEXT else raw["text"].strip()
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
                    "variables": strings("exact variable names"),
                    "rationale": {"type": "string"},
                    "matches_objective": {"type": "boolean"},
                },
                ["id", "text", "variables"],
            ),
        },
    },
    ["questions"],
)


class QuestionsAnswer(BaseModel):
    """An accepted answer; a replay skips the check, so the built questions are here."""

    reply: dict[str, Any]
    questions: list[dict[str, Any]] = Field(default_factory=list)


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
        return QuestionsAnswer(reply=args, questions=questions), []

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
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Valid questions (still in the model's order) and a log."""
    template = load("propose")
    objective = objective_of(case)
    max_questions = ctx.settings.max_questions
    nonce = nonce_for(ctx, "propose")
    user = render(
        template["user"],
        objective=objective or "No objective was given",
        domains=prompt_json(case.domains),
        intent_kind=case.intent.kind.value,
        intent_text=case.intent.text,
        context=_context_text(case),
        notes=notes or "none",
        variables=frame(
            prompt_json(
                [
                    variable_view(v)
                    | row_counts_shown(
                        v.summary.n_valid, v.summary.n_missing, ctx.settings.min_cell
                    )
                    for v in card.variables
                ]
            ),
            nonce,
        ),
    )
    result = call_blocking(
        ctx,
        CALL,
        whole=True,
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
    if result is None:  # the call ran out of time
        raise StepError("LLM_ERROR", "The model call for research questions ran out of time")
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
        return earlier[:max_questions], log
    log["replies"].append(answer.reply)
    return answer.questions[:max_questions], log


# -- code: counts and order --------------------------------------------------------------


def rank_questions(
    card: DataCard, accepted: list[dict[str, Any]], counts: list[int], objective: str | None
) -> list[dict[str, Any]]:
    """The accepted questions with their complete-case counts and concerns, best first and
    numbered Q1, Q2, ... A question that matches the researcher's objective comes first."""
    questions = [Question.model_validate(q) for q in accepted]
    for question, n in zip(questions, counts, strict=True):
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
    return final
