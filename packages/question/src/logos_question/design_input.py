"""Build ED's design input from a verified HWS snapshot and explicitly supplied fields."""

from __future__ import annotations

import json
from datetime import datetime
from importlib.resources import files
from typing import Any

from jsonschema import Draft202012Validator

from logos_question.handoff import read_snapshot
from logos_question.objects import Handed

SCHEMA = json.loads(files("logos_question").joinpath("design-input.schema.json").read_text("utf-8"))
Draft202012Validator.check_schema(SCHEMA)
_VALIDATOR = Draft202012Validator(SCHEMA)


class InputRefused(ValueError):
    def __init__(self, message: str, *, code: str = "INPUT_INVALID") -> None:
        super().__init__(message)
        self.code = code


def _question_target(question: dict[str, Any], specs: Any) -> dict[str, Any]:
    """The one design target of a handoff with no hypothesis: the question itself, in its own
    words and with when it counts as answered. It predicts nothing, so it names no prediction
    and no refuting result (a describe or measure question has none to name)."""
    if not isinstance(specs, list) or len(specs) != 1 or not isinstance(specs[0], dict):
        raise InputRefused(
            "This handoff has no hypothesis: supply the design fields for its question, once",
            code="INPUT_INCOMPLETE",
        )
    spec = specs[0]
    named = spec.get("id") not in (None, question.get("id"))
    if named or spec.get("kind") not in (None, "question"):
        raise InputRefused(f"The design target must be the question {question.get('id')}")
    if "prediction" in spec or "falsification" in spec:
        raise InputRefused("A question makes no prediction: hand on a hypothesis to test one")
    # the question stage's words when it gave them; else the researcher's, given here
    answered_when = (question.get("done_when") or "").strip() or spec.get("answered_when")
    if not answered_when:
        raise InputRefused(
            "The question does not say when it is answered: give answered_when",
            code="INPUT_INCOMPLETE",
        )
    return {
        **spec,
        "kind": "question",
        "id": question["id"],
        "statement": question["text"],
        "answered_when": answered_when,
    }


def build(snapshot: Handed, fields: dict[str, Any], *, at: datetime) -> dict[str, Any]:
    document = read_snapshot(snapshot)
    approved = {h["id"]: h for h in document["hypotheses"]}
    specs = fields.get("hypotheses")
    if not approved:
        return _validated(
            fields, snapshot, at, [_question_target(document.get("question") or {}, specs)]
        )
    if not isinstance(specs, list) or not specs:
        raise InputRefused(
            "Supply the design fields for at least one approved hypothesis", code="INPUT_INCOMPLETE"
        )
    hypotheses = []
    seen: set[str] = set()
    for spec in specs:
        if not isinstance(spec, dict) or not isinstance(spec.get("id"), str):
            raise InputRefused("Each design hypothesis must have an approved hypothesis ID")
        hypothesis_id = spec["id"]
        if hypothesis_id not in approved or hypothesis_id in seen:
            raise InputRefused(f"{hypothesis_id} must name a distinct approved hypothesis")
        seen.add(hypothesis_id)
        original = approved[hypothesis_id]
        question = document.get("question") or {}
        role = {
            "associate": "y",
            "compare": "measure",
            "predict": "target",
            "effect": "outcome",
        }.get(question.get("family"))
        named_outcomes = original["columns"].get(role, []) if role else []
        outcome = spec.get("outcome")
        if (
            named_outcomes
            and isinstance(outcome, dict)
            and isinstance(column := outcome.get("column"), str)
            and column not in named_outcomes
        ):
            raise InputRefused(
                f"{hypothesis_id} must use an approved outcome column: {', '.join(named_outcomes)}"
            )
        origin = spec.get("origin")
        if original["look"] == "after" and (
            not isinstance(origin, dict) or origin.get("kind") != "exploration"
        ):
            raise InputRefused(f"{hypothesis_id}.origin.kind must be exploration after looking")
        model = {
            **spec,
            "statement": original["statement"],
            "falsification": original["refuted_if"],
        }
        if original["prediction"] is not None:
            model["prediction"] = original["prediction"]
        hypotheses.append(model)
    return _validated(fields, snapshot, at, hypotheses)


def _validated(
    fields: dict[str, Any], snapshot: Handed, at: datetime, hypotheses: list[dict[str, Any]]
) -> dict[str, Any]:
    output = {
        **fields,
        "schema": "logos.design-input/1.0",
        "produced_by": snapshot.by,
        "produced_at": at.isoformat(),
        "hypotheses": hypotheses,
    }
    errors = sorted(_VALIDATOR.iter_errors(output), key=lambda error: error.json_path)
    if errors:
        detail = "; ".join(f"{e.json_path}: {e.message}" for e in errors)
        missing = all(error.validator == "required" for error in errors)
        code = "INPUT_INCOMPLETE" if missing else "INPUT_INVALID"
        raise InputRefused(detail, code=code)
    return output
