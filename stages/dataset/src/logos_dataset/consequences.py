"""What each of the findings that matter most means for the question, in the student's words. Code
keeps the table of consequences (``impact.CONSEQUENCES``); a model only phrases the line of the
table for the question, one sentence for each finding. Code keeps a sentence only when it points
at a finding it was given and holds no number, so it cannot state a fact the table does not. The
sentences are stored with a digest of what they were written from; the card prints them in place of
the table's line, and prints the table's line when no sentence was kept."""

from __future__ import annotations

import hashlib
from typing import Any

from logos_engine import Finish, RunContext, run_call_blocking
from logos_engine.framing import RULE, frame, nonce_for
from logos_engine.harness import Actor, Workspace
from logos_engine.harness.tool_rules import ToolRule, describe, violations
from logos_engine.provider import ProviderError, ServiceUnavailable
from pydantic import BaseModel

from logos_dataset import impact
from logos_dataset.ask import REPAIRS, SUBMIT, prompt_json, repair_problems
from logos_dataset.prompts import load, render
from logos_dataset.workspace import findings_of, limits_of, put, question_columns

NOTES = "consequence_notes"
MAX_TEXT = 240


class Consequences(BaseModel):
    consequences: list[dict[str, Any]]


def objective_of(ws: Workspace) -> str:
    return str((ws.get("intent") or {}).get("objective") or "").strip()


def points_of(ws: Workspace) -> list[dict[str, Any]]:
    """The points the card puts first that have a consequence in the table."""
    return [
        p
        for p in impact.key_points(
            findings_of(ws), question_columns(ws), limits_of(ws).top_findings
        )
        if p["consequence"]
    ]


def _digest(question: str, points: list[dict[str, Any]]) -> str:
    body = prompt_json([question, [(p["finding"], p["consequence"]) for p in points]])
    return hashlib.sha256(body.encode()).hexdigest()


def _known(subject: tuple[set[str], Any]) -> str | None:
    ids, item = subject
    if isinstance(item, dict) and item.get("finding") in ids:
        return None
    return "an item names no finding that was given"


def _text(subject: tuple[set[str], Any]) -> str:
    item = subject[1]
    return item.get("text") if isinstance(item, dict) and isinstance(item.get("text"), str) else ""


def _sentence(subject: tuple[set[str], Any]) -> str | None:
    text = _text(subject).strip()
    if text and len(text) <= MAX_TEXT and text.endswith("."):
        return None
    return f"a text is empty, longer than {MAX_TEXT} characters or does not end with a period"


RULES = (
    ToolRule(
        "Give one item for each finding, with its finding id exactly as given.",
        _known,
        "answer only for the findings given, with finding as written",
    ),
    ToolRule(
        f"Each text is one sentence of at most {MAX_TEXT} characters that ends with a period.",
        _sentence,
        "write one short sentence that ends with a period",
    ),
    ToolRule(
        "Use no number at all.",
        lambda s: "a text holds a digit" if any(c.isdigit() for c in _text(s)) else None,
        "say it without digits",
    ),
    ToolRule(
        "Do not use an ellipsis.",
        lambda s: "a text holds an ellipsis" if "…" in _text(s) or "..." in _text(s) else None,
        "end the sentence in full",
    ),
)


def problems(ids: set[str], item: Any) -> list[str]:
    """What is wrong with one item of an answer; empty when code keeps its sentence."""
    label = item.get("finding") if isinstance(item, dict) else None
    return [f"{label}: {p}" for _, p in violations(RULES, (ids, item))]


def _check(ids: set[str], repair: str):
    def validate(args: dict[str, Any], trace: Any) -> tuple[Consequences | None, list[str]]:
        given = args.get("consequences")
        if not isinstance(given, list):
            return None, repair_problems(repair, ["send consequences as a list"])
        found = {i.get("finding") if isinstance(i, dict) else None: problems(ids, i) for i in given}
        errors = {k or "unknown": v for k, v in found.items() if v}
        if errors and not trace.final:
            return None, repair_problems(repair, errors)
        return Consequences(consequences=[i for i in given if not problems(ids, i)]), []

    return validate


def due(ctx: RunContext, ws: Workspace) -> bool:
    """Whether the sentences are written now: the setting is on, the stage has a verdict (the
    findings are final enough), the run has a question and the points changed since the last
    sentences."""
    if not getattr(ctx.settings, "phrase_consequences", False) or not objective_of(ws):
        return False
    if ws.get("fitness") is None:
        return False
    points = points_of(ws)
    return bool(points) and (ws.get(NOTES) or {}).get("for") != _digest(objective_of(ws), points)


def phrase(ctx: RunContext, ws: Workspace) -> None:
    """Write the sentences when they are due and store them with the digest they were written
    from. A model that fails, or an answer that fails the checks, leaves the table's lines."""
    if not due(ctx, ws):
        return
    question, points = objective_of(ws), points_of(ws)
    ids = {p["finding"] for p in points}
    template = load("consequences")
    nonce = nonce_for(ctx, "phrase-consequences")
    shown = [
        {"finding": p["finding"], "finding_text": p["text"], "consequence": p["consequence"]}
        for p in points
    ]
    task = render(template["user"], question=question, findings=frame(prompt_json(shown), nonce))
    notes: dict[str, str] = {}
    try:
        result = run_call_blocking(
            ctx,
            "phrase_consequences",
            role="stage",
            system=f"{describe(template['system'], RULES)}\n\n{RULE}",
            task=task,
            finish=Finish(
                Consequences, lambda output, trace: [], validate=_check(ids, template["repair"])
            ),
            repairs=REPAIRS,
            finish_name=SUBMIT,
        )
        if result.output is not None:
            notes = {i["finding"]: i["text"].strip() for i in result.output.consequences}
    except (ProviderError, ServiceUnavailable):
        notes = {}
    put(ws, NOTES, {"for": _digest(question, points), "notes": notes}, Actor.code)
