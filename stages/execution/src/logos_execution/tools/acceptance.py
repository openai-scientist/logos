"""accept_claim: the researcher accepts the final claim of one main hypothesis, after the unseal
and the interpretation, with a sentence of their own words (the teach-back). Accepting is the
researcher's act: the agent proposes it, the question carries the claim and what it does not show,
and code stores the sentence the researcher typed and who typed it. Code never grades the
sentence: a list of words cannot tell whether it understood the limit, so none is checked."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from logos_analysis.finding import bound_from
from logos_analysis.verdict import direction_of, rules_out
from logos_contract.actions import ActionGroup, ActionType
from logos_contract.handoff_finding import CLAIM_WORDS, PLACE_WORDS, bound_words
from logos_engine import Tool
from logos_engine.context import RunContext
from logos_engine.harness import (
    Actor,
    HarnessTool,
    Workspace,
    answer_text,
    answered_by,
    current_workspace,
)
from logos_engine.harness.tool_rules import ToolRule, describe, observation, violations
from pydantic import BaseModel, Field

from logos_execution import handoff
from logos_execution.report.judge import REPORTED_ONLY, metric_mismatch
from logos_execution.report.render import _method_words
from logos_execution.tools.common import refuse
from logos_execution.workspace import hypothesis_of, listing, now, plan_of, put, sealed

KEY = "claim_acceptances"
TOOL = "accept_claim"
ACCEPT_CLAIM = ActionType(name="execution.accept_claim", group=ActionGroup.pinned)
ACTIONS = {ACCEPT_CLAIM.name: ACCEPT_CLAIM}


@dataclass(frozen=True)
class _Call:
    """What a rule reads: the run, its workspace and the arguments of the call."""

    ctx: RunContext | None
    ws: Workspace
    args: Any


def accepted_ids(ws: Workspace) -> set[str]:
    """The hypotheses whose final claim the researcher accepted."""
    return {a["hypothesis_id"] for a in listing(ws, KEY) if a.get("accepted")}


def main_hypotheses(ws: Workspace) -> list[str]:
    """The hypotheses of the plan that have a verdict for their main program, in plan order."""
    judged = {v["experiment_id"] for v in listing(ws, "verdicts")}
    return [h["id"] for h in plan_of(ws).hypotheses if h["program"]["experiment_id"] in judged]


def open_hypotheses(ws: Workspace) -> list[str]:
    """The main hypotheses whose final claim is not accepted yet."""
    done = accepted_ids(ws)
    return [hid for hid in main_hypotheses(ws) if hid not in done]


def _open(call: _Call) -> str | None:
    if call.ws.get("blind_end"):
        return "the run ended before the unseal, so there is no claim to accept"
    if sealed(call.ws):
        return "the results are sealed; a claim is accepted after the unseal"
    if call.ws.get("interpretation") is None:
        return "the interpretation is not written yet; accept the claim after interpret"
    return None


def _hypothesis(call: _Call) -> str | None:
    hid = call.args.hypothesis_id
    if hypothesis_of(plan_of(call.ws), hid) is None:
        return f"{hid} is not a hypothesis of the plan"
    if hid not in main_hypotheses(call.ws):
        return f"{hid} has no verdict of its main program, so it has no claim to accept"
    return None


def _once(call: _Call) -> str | None:
    if call.args.hypothesis_id in accepted_ids(call.ws):
        return f"the claim of {call.args.hypothesis_id} is accepted already"
    return None


RULES = (
    ToolRule(
        "The results are unsealed and the interpretation is written.",
        _open,
        "accept the claim after request_unseal and interpret",
    ),
    ToolRule(
        "The hypothesis is one of the plan and its main program has a verdict.",
        _hypothesis,
        "name a hypothesis id of the plan that has a verdict",
    ),
    ToolRule("A claim is accepted once.", _once, "accept a claim that is still open"),
)


class AcceptArgs(BaseModel):
    hypothesis_id: str = Field(
        description="The hypothesis whose final claim the researcher accepts."
    )


def _main_verdict(ws: Workspace, hid: str) -> dict[str, Any] | None:
    mains = {h["id"]: h["program"]["experiment_id"] for h in plan_of(ws).hypotheses}
    return next(
        (
            v
            for v in handoff.layered_verdicts(ws)
            if v["hypothesis_id"] == hid and v["experiment_id"] == mains.get(hid)
        ),
        None,
    )


def _bound_line(ws: Workspace, hypothesis: dict[str, Any], found: dict[str, Any]) -> str:
    """What the interval of the main program rules out against the margin (``rules_out``); empty
    when the result has no interval or its scale is not the margin's."""
    rule = hypothesis.get("decision_rule") or {}
    estimate = (handoff.all_results(ws).get(found["experiment_id"]) or {}).get("estimate")
    if estimate is None or metric_mismatch(estimate, rule) is not None:
        return ""
    ruled = rules_out(
        direction_of(rule), rule.get("sesoi"), (estimate.get("ci90_low"), estimate.get("ci90_high"))
    )
    return bound_words(bound_from(ruled)) if ruled is not None else ""


#: How the program ran, in plain words; the states stay apart from the verdict and the assessment.
_RUN_WORDS = {
    "computed": "computed",
    "not_computed": "no estimate was computed",
    "blind_end": "the run ended before the results were unsealed",
    "deviated": "computed, with a deviation from the lock",
    "control_failed": "the released result did not match its receipt, so it was not used",
}


def _three_states(found: dict[str, Any], assessment: dict[str, Any]) -> str:
    """The run state, the place of the estimate against the margin (the verdict) and the claim
    assessment, each in the words a researcher reads and each kept apart."""
    state = (found.get("execution_status") or {}).get("state")
    value = assessment.get("value")
    return (
        f"How the program ran: {_RUN_WORDS.get(state, state or 'not given')}; where the estimate "
        f"falls against the margin: {PLACE_WORDS.get(found['verdict'], found['verdict'])}; "
        f"claim assessment: {CLAIM_WORDS.get(value, value or 'not given')}."
    )


def _reported_check_line(ws: Workspace, found: dict[str, Any]) -> str:
    """The checks of the main program that found a problem and bear on no claim, each with its p
    and the standard errors the interval uses, read from the same result row the package reads;
    empty when there is none."""
    result = handoff.all_results(ws).get(found["experiment_id"]) or {}
    lines = []
    for d in result.get("diagnostics") or []:
        if d.get("bad") and d.get("check") in REPORTED_ONLY:
            p = "" if d.get("value") is None else f", p {d['value']}"
            used = _method_words(result) or "as the result states"
            lines.append(
                f"Check reported, bears on no claim: {str(d['check']).replace('_', ' ')}{p}; the "
                f"interval uses standard errors {used}."
            )
    return " ".join(lines)


def _claim_words(ws: Workspace, hid: str) -> str:
    """The claim in plain words for the question: the statement of the hypothesis, the headline
    (the estimate, its interval, the size against the margin and the single strongest reason to
    distrust it), one line of what the interval rules out, and the three states that stay apart:
    how the program ran, the verdict and the assessment. Every word is from the plan or from
    code."""
    hypothesis = hypothesis_of(plan_of(ws), hid) or {}
    found = _main_verdict(ws, hid)
    head = f"Accept the final claim of {hid}: {hypothesis.get('statement', hid)}"
    if found is None:
        return head
    assessment = found.get("assessment") or {}
    read = (found.get("headline") or {}).get("text")
    bound = _bound_line(ws, hypothesis, found)
    reported = _reported_check_line(ws, found)
    return (
        f"{head} "
        + (f"What the data show: {read} " if read else "")
        + (f"{bound} " if bound else "")
        + (f"{reported} " if reported else "")
        + f"({_three_states(found, assessment)}) "
        "Say in your own words what this claim means and what it does not mean."
    )


def _describe(args: AcceptArgs) -> str:
    return _claim_words(current_workspace(), args.hypothesis_id)


def _precheck(args: AcceptArgs) -> str | None:
    found = violations(RULES, _Call(None, current_workspace(), args))
    return "; ".join(problem for _, problem in found) if found else None


def _accept(ctx: RunContext, args: AcceptArgs) -> dict[str, Any]:
    ws = current_workspace()
    if found := violations(RULES, _Call(ctx, ws, args)):
        return observation(found)
    if answered_by() != "researcher":
        return refuse(
            "only the researcher accepts a claim, and no researcher answered; the claim stays "
            "open and the run ends with it as a gap, so call cannot_repair for this item"
        )
    sentence = answer_text()
    if not sentence:
        return refuse(
            "the researcher approved without writing their sentence; the claim is accepted with "
            "one sentence of their own words, so ask again"
        )
    entry = {
        "hypothesis_id": args.hypothesis_id,
        "accepted": True,
        "teach_back": sentence,
        "by": "user",
        "at": now(),
    }
    put(ws, KEY, [*listing(ws, KEY), entry], Actor.user)
    return {"ok": True, **entry, "still_open": open_hypotheses(ws)}


def acceptance_tools() -> list[HarnessTool]:
    return [
        HarnessTool(
            Tool(
                TOOL,
                describe(
                    "Propose that the researcher accepts the final claim of one main hypothesis, "
                    "after the unseal and the interpretation. The researcher approves with one "
                    "sentence of their own words that says what the result shows and what it "
                    "does not; code stores their sentence and never writes or grades it. "
                    "Without a researcher the claim stays open and the run ends with it as a "
                    "gap. The verdict, the assessment and every number stay as code computed "
                    "them.",
                    RULES,
                    ['{"hypothesis_id": "H1"}'],
                ),
                AcceptArgs,
                _accept,
                memo=False,
                mutates=True,
            ),
            ACCEPT_CLAIM.name,
            describe=_describe,
            precheck=_precheck,
            writes=(KEY,),
        ),
    ]
