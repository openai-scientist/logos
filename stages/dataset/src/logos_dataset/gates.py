"""A gate in plain words. Code finds the columns that have no value at some levels of another
column (``gated_missing``); a model reads the labels and descriptions of the two columns and says,
in one sentence, the likely reason ("the question was asked only of people who have a job"). Code
keeps the sentence only when it matches the pattern code found: it names both columns, holds every
level of the gate and no number the levels lack. The reading is stored beside the finding as a
reading, never as a fact, and the model sees names, labels and descriptions, never a data row."""

from __future__ import annotations

import re
from typing import Any

from logos_contract.handoff_dataset import Finding
from logos_engine import Finish, RunContext, run_call_blocking
from logos_engine.framing import RULE, frame, nonce_for
from logos_engine.provider import ProviderError, ServiceUnavailable
from pydantic import BaseModel

from logos_dataset.ask import REPAIRS, SUBMIT, drop_empty, prompt_json, repair_problems
from logos_dataset.prompts import load, render
from logos_dataset.workspace import Workspace, findings_of, put_findings

CHECK_ID = "gated_missing"
MAX_EXPLANATION = 240
#: Below this share of the empty cells the gate does not account for them, so it explains nothing.
MIN_GATED_SHARE = 0.9
READING = "A model reads the pattern as: "
_NUMBER = re.compile(r"\d+(?:\.\d+)?")


class Explanations(BaseModel):
    explanations: list[dict[str, Any]]


def _key(finding: dict[str, Any]) -> tuple[str, str]:
    column, by = finding["columns"]
    return column, by


def _explains(finding: dict[str, Any]) -> bool:
    statistic = finding.get("statistic") or {}
    return (
        finding["check_id"] == CHECK_ID
        and len(finding.get("columns", [])) == 2
        and bool(finding.get("levels"))
        and (statistic.get("value") or 0) >= MIN_GATED_SHARE
        and not finding.get("explanation")
    )


def problems(finding: dict[str, Any], text: Any) -> list[str]:
    """What is wrong with the sentence ``text`` for the gate ``finding``; empty when it is kept."""
    if not isinstance(text, str) or not text.strip():
        return ["explanation is a sentence as text"]
    column, by = _key(finding)
    errors: list[str] = []
    if len(text) > MAX_EXPLANATION or not text.strip().endswith("."):
        errors.append(f"explanation is at most {MAX_EXPLANATION} characters and ends with a period")
    for name in (column, by):
        if name not in text:
            errors.append(f"name the column {name} exactly as written")
    missing = [level for level in finding["levels"] if level not in text]
    if missing:
        errors.append(f"write every level exactly as given; left out: {', '.join(missing)}")
    allowed = set(_NUMBER.findall(" ".join(finding["levels"])))
    if not set(_NUMBER.findall(text)) <= allowed:
        errors.append("use no number that is not inside a level")
    if "…" in text or "..." in text:
        errors.append("do not use an ellipsis")
    return errors


def _view(finding: dict[str, Any], variables: dict[str, dict[str, Any]]) -> dict[str, Any]:
    column, by = _key(finding)

    def described(name: str) -> dict[str, Any]:
        v = variables.get(name, {})
        return drop_empty(
            {
                "name": name,
                "label": v.get("label"),
                "description": v.get("description"),
                "concept": v.get("concept"),
            }
        )

    return {"column": described(column), "by": described(by), "levels": finding["levels"]}


def _check(candidates: dict[tuple[str, str], dict[str, Any]], repair: str):
    def validate(args: dict[str, Any], trace: Any) -> tuple[Explanations | None, list[str]]:
        given = args.get("explanations")
        if not isinstance(given, list):
            return None, repair_problems(repair, ["send explanations as a list"])
        valid: list[dict[str, Any]] = []
        errors: dict[str, list[str]] = {}
        for item in given:
            key = (item.get("column"), item.get("by")) if isinstance(item, dict) else None
            if key not in candidates:
                errors["unknown gate"] = [
                    "answer only for the gates given, with column and by as written"
                ]
                continue
            found = problems(candidates[key], item.get("explanation"))
            if found:
                errors[f"{key[0]} by {key[1]}"] = found
            else:
                valid.append(item)
        if errors and not trace.final:
            return None, repair_problems(repair, errors)
        return Explanations(explanations=valid), []

    return validate


def explain(ctx: RunContext, ws: Workspace) -> None:
    """Add to each gate finding that code can match a plain reading from a model, when the setting
    is on. A gate the model leaves unexplained, or explains with a sentence that fails the checks,
    keeps only the sentence code wrote."""
    if not getattr(ctx.settings, "explain_gates", False):
        return
    found = [f for f in findings_of(ws) if _explains(f)]
    if not found:
        return
    candidates = {_key(f): f for f in found}
    variables = {v["name"]: v for v in ws.get("data_card")["variables"]}
    template = load("gates")
    nonce = nonce_for(ctx, "explain-gates")
    task = render(
        template["user"],
        gates=frame(prompt_json([_view(f, variables) for f in found]), nonce),
    )
    try:
        result = run_call_blocking(
            ctx,
            "explain_gates",
            role="stage",
            system=f"{template['system']}\n\n{RULE}",
            task=task,
            finish=Finish(
                Explanations,
                lambda output, trace: [],
                validate=_check(candidates, template["repair"]),
            ),
            repairs=REPAIRS,
            finish_name=SUBMIT,
        )
    except (ProviderError, ServiceUnavailable):
        return
    if result.output is None:
        return
    said = {(i["column"], i["by"]): i["explanation"].strip() for i in result.output.explanations}
    put_findings(
        ws,
        [
            Finding.model_validate(
                {
                    **f,
                    "explanation": said[key],
                    "text": f"{f.get('text', '')} {READING}{said[key]} (a reading, not confirmed)",
                }
            )
            for key, f in candidates.items()
            if key in said and not problems(f, said[key])
        ],
    )
