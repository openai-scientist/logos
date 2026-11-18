"""accept_claim: the researcher accepts the final claim of one main hypothesis, after the unseal
and the interpretation, with a sentence of their own words (the teach-back). Accepting is the
researcher's act: the agent proposes it, the question carries the claim and what it does not show,
and code stores the sentence the researcher typed and who typed it. Code never grades the
sentence: when it names no word of the result's strongest limit, code stores a warning beside it
and accepts it all the same."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from logos_contract.actions import ActionGroup, ActionType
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


#: The words a teach-back may use to name each kind of strongest limit (``report.headline``).
_LIMIT_WORDS = {
    "association": ("associat", "correlat", "cause", "causal", "confound", "link", "not prove"),
    "power": ("power", "too few", "too little", "small sample", "sample size", "more data"),
    "seen_before": ("before", "earlier", "again", "seen", "same rows", "not new", "re-anal"),
    "second_path": ("once", "second", "check", "verif", "confirm"),
    "invalid": ("valid", "timing", "order"),
    "conditional": ("condition", "timing", "order", "recorded", "depends"),
    "deviated": ("deviat", "changed", "not as locked", "amend"),
}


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


def _margin_words(hypothesis: dict[str, Any]) -> str:
    rule = hypothesis.get("decision_rule") or {}
    if rule.get("sesoi") is None:
        return "The plan set no margin that matters, so only the direction is judged."
    unit = f" {rule['sesoi_unit']}" if rule.get("sesoi_unit") else ""
    return f"The margin that matters is {rule['sesoi']:.3g}{unit}."


def _claim_words(ws: Workspace, hid: str) -> str:
    """The claim in plain words for the question: the statement of the hypothesis, then the
    headline (the estimate, its interval, the size against the margin and the single strongest
    reason to distrust it), the margin, and the verdict and assessment last. Every word is from
    the plan or from code."""
    hypothesis = hypothesis_of(plan_of(ws), hid) or {}
    found = _main_verdict(ws, hid)
    head = f"Accept the final claim of {hid}: {hypothesis.get('statement', hid)}"
    if found is None:
        return head
    assessment = found.get("assessment") or {}
    read = (found.get("headline") or {}).get("text")
    return (
        f"{head} "
        + (f"What the data show: {read} " if read else "")
        + f"{_margin_words(hypothesis)} (Verdict {found['verdict']}; assessment "
        f"{assessment.get('value', 'not given')}: {assessment.get('reason', 'no reason given')}.) "
        "Write in one sentence of your own what this result shows, and what limits it."
    )


def teach_back_warning(sentence: str, verdict: dict[str, Any] | None) -> str:
    """A warning when the teach-back names no word of the strongest limit of the result, or an
    empty string. It never refuses: the sentence is the researcher's, and the warning only says
    what it leaves out."""
    limit = (verdict or {}).get("headline") or {}
    words = _LIMIT_WORDS.get(str(limit.get("limit")))
    if not words or any(word in sentence.lower() for word in words):
        return ""
    return (
        "the sentence does not name the strongest limit of this result, which reads: "
        f"{str(limit.get('text', '')).strip()}"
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
    if warning := teach_back_warning(sentence, _main_verdict(ws, args.hypothesis_id)):
        entry["warning"] = warning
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
