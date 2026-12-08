"""record_finding: the sentence the Engineer writes about what it found, with every number a
``{{ref:<hypothesis>.<field>}}`` mark that code fills from the result of the hypothesis's main
program (S1). A finding is the agent's own record, not a verdict: code stores it with the filled
text, the marks it rests on and the computations those numbers came from, and changes no verdict,
grade or claim assessment."""

from __future__ import annotations

import re
from typing import Any, Literal

from logos_engine import Tool, observe
from logos_engine.context import RunContext
from logos_engine.harness import Actor, Workspace
from pydantic import BaseModel, Field

from logos_execution import handoff, tree
from logos_execution.tools.common import refuse, words_refusal
from logos_execution.workspace import hypothesis_of, listing, now, plan_of, put, sealed

KEY = "findings"
_MARK = re.compile(r"\{\{ref:([^}]*)\}\}")
_FIELDS = ("estimate", "interval", "interval90", "p_value", "n_used")
Strength = Literal["supported", "not_supported", "inconclusive", "exploratory"]


class FindingArgs(BaseModel):
    hypothesis_id: str
    sentence: str = Field(
        min_length=10,
        max_length=600,
        description="What you found about this hypothesis, in the language of the run. Every "
        "number is a mark {{ref:<hypothesis id>.<field>}} with the field estimate, interval, "
        "interval90, p_value or n_used; code prints the number. Other digits are refused.",
    )
    limits: str = Field(
        min_length=10,
        max_length=600,
        description="What limits this finding (a bad check, one computation, a post hoc "
        "variant, rows an earlier run had seen), in the language of the run, with numbers only "
        "as marks.",
    )
    strength: Strength = Field(
        description="How strong the evidence reads, from the evidence state and the checks: "
        "never stronger than the state allows."
    )
    evidence: list[str] = Field(
        default_factory=list,
        description="The objects or computations you read for it (an object name, a node id, an "
        "entry id of the envelope).",
    )


def _filled(estimate: dict[str, Any] | None, field: str) -> str | None:
    if estimate is None:
        return None
    match field:
        case "estimate":
            return f"{estimate['value']:.3g}"
        case "interval":
            return f"[{estimate['ci_low']:.3g}, {estimate['ci_high']:.3g}] (95% CI)"
        case "interval90":
            return f"[{estimate['ci90_low']:.3g}, {estimate['ci90_high']:.3g}] (90% CI)"
        case "p_value":
            return f"{estimate['p_value']:.3g}"
        case "n_used":
            return str(estimate["n_used"])
    return None


def fill_marks(ws: Workspace, text: str) -> tuple[str, list[str]]:
    """``text`` with each mark replaced by its number, and the marks that name no number."""
    plan, results = plan_of(ws), handoff.all_results(ws)
    unresolved: list[str] = []

    def number(match: re.Match[str]) -> str:
        owner, _, field = match.group(1).partition(".")
        hypothesis = hypothesis_of(plan, owner)
        estimate = (
            (results.get(hypothesis["program"]["experiment_id"]) or {}).get("estimate")
            if hypothesis is not None
            else None
        )
        filled = _filled(estimate, field) if field in _FIELDS else None
        if filled is None:
            unresolved.append(match.group(1))
            return match.group(0)
        return filled

    return _MARK.sub(number, text), unresolved


def _refused(ws: Workspace, args: FindingArgs) -> str | None:
    if tree.explore_round(ws):
        return "an explore round records no finding here; choose_findings is its record"
    if sealed(ws):
        return "the results are sealed until request_unseal succeeds; a finding rests on them"
    if hypothesis_of(plan_of(ws), args.hypothesis_id) is None:
        return f"{args.hypothesis_id} is not a hypothesis of the plan"
    for text in (args.sentence, args.limits):
        if reason := words_refusal(ws, text):
            return reason
    return None


def record_finding_tool(ws: Workspace) -> Tool[Any]:
    def run(ctx: RunContext, args: FindingArgs) -> dict[str, Any]:
        if reason := _refused(ws, args):
            return refuse(reason)
        sentence, bad = fill_marks(ws, args.sentence)
        limits, bad_limits = fill_marks(ws, args.limits)
        if unresolved := [*bad, *bad_limits]:
            return refuse(
                f"{', '.join(unresolved)} names no number of a result: use {{{{ref:H1.estimate}}}} "
                f"with a hypothesis of the plan and a field of {', '.join(_FIELDS)}"
            )
        entry = {
            "id": f"F{len(listing(ws, KEY)) + 1}",
            "hypothesis_id": args.hypothesis_id,
            "sentence": sentence,
            "limits": limits,
            "strength": args.strength,
            "marks": sorted({*_MARK.findall(args.sentence), *_MARK.findall(args.limits)}),
            "evidence": args.evidence,
            "at": now(),
        }
        put(ws, KEY, [*listing(ws, KEY), entry], Actor.agent)
        observe("finding", [entry["id"]])
        return {"ok": True, **entry}

    return Tool(
        "record_finding",
        "Record, in your own words, what you found about one hypothesis: the sentence, what limits "
        "it and how strong the evidence reads. Every number is a {{ref:H1.estimate}} mark that "
        "code fills from the result; digits you type yourself are refused. The record is yours, "
        "not a verdict: it changes no verdict, grade or claim assessment, and the package states "
        "it as the agent's.",
        FindingArgs,
        run,
        mutates=True,
    )
