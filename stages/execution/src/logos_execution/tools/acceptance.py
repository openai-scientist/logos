"""accept_claim: the researcher accepts the final claim of one main hypothesis, after the unseal
and the interpretation, with a sentence of their own words (the teach-back). Accepting is the
researcher's act: the agent proposes it, the question carries the claim and what it does not show,
and code stores the sentence the researcher typed and who typed it. Code never grades the
sentence: a list of words cannot tell whether it understood the limit, so none is checked."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from logos_engine import AskOption, Tool, observe, statements
from logos_engine.ask_text import with_background
from logos_engine.context import RunContext
from logos_engine.harness import Actor, Workspace
from logos_engine.harness.tool_rules import ToolRule, describe, violations
from pydantic import BaseModel, Field

from logos_execution import handoff, names
from logos_execution.checkpoints import CHECKPOINTS
from logos_execution.report_words import TEMPLATES, say
from logos_execution.tools.common import refuse, words_refusal
from logos_execution.tools.finding import fill_marks
from logos_execution.workspace import hypothesis_of, listing, now, plan_of, put, sealed

KEY = "claim_acceptances"
#: The claims the researcher rejected, apart from the acceptances so that none reads as one.
REJECTED = "claim_rejections"
TOOL = "accept_claim"
ACCEPT_CLAIM = "execution.accept_claim"
APPROVE, REJECT = "approve", "reject"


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
    explanation: str = Field(
        "",
        max_length=500,
        description="What you want the researcher to weigh before they write their sentence: "
        "what the result rests on and what limits it, from your reading of the records. Write it "
        "in the run language and in plain words. A number appears only as a {{ref:...}} mark; "
        "code prints the numbers and the three states below it.",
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


#: The longest statement of a hypothesis the question quotes; the whole one is in the report.
_STATEMENT_MAX = 160

_RUN_KEYS = {
    "computed": "run_computed",
    "not_computed": "run_not_computed",
    "blind_end": "run_blind_end",
    "deviated": "run_deviated",
    "control_failed": "run_control_failed",
}


def _short(value: Any) -> str:
    """A number as the question prints it: three significant digits, never the raw float."""
    if value is None:
        return "-"
    if isinstance(value, bool) or not isinstance(value, int | float):
        return str(value)
    return str(value) if isinstance(value, int) else f"{value:.3g}"


def _cut(text: str, width: int) -> str:
    line = " ".join(str(text).split())
    return line if len(line) <= width else line[: width - 3].rsplit(" ", 1)[0] + "..."


def _three_states(found: dict[str, Any], assessment: dict[str, Any], lang: str) -> str:
    """The run state, the place of the estimate against the margin (the verdict) and the claim
    assessment, each in the words a researcher reads and each kept apart."""
    state = (found.get("execution_status") or {}).get("state")
    value = assessment.get("value")
    verdict = found["verdict"]
    place = f"place_{verdict}"
    if "no_margin" in (assessment.get("codes") or []):
        # a verdict read against zero is no place against a margin nobody stated
        place = f"place_zero_{verdict}" if f"place_zero_{verdict}" in TEMPLATES else "place_zero"
    assess = f"assess_{value}"
    return say(
        "claim_states",
        lang,
        ran=say(_RUN_KEYS[state], lang)
        if state in _RUN_KEYS
        else (state or say("not_given", lang)),
        place=say(place, lang) if place in TEMPLATES else verdict,
        assessment=say(assess, lang) if assess in TEMPLATES else (value or say("not_given", lang)),
    )


def second_path_line(result: dict[str, Any], lang: str) -> str:
    """What the second, independent computation of the main result found, as the state it is in
    (S5): the same result, another number, or no second computation."""
    status = (result.get("second_path") or {}).get("status")
    key = {"equal": "claim_s5_equal", "differs": "claim_s5_differs"}.get(status, "claim_s5_once")
    return say(key, lang)


def _estimate_line(result: dict[str, Any], lang: str) -> str:
    """The main result: the estimate, its 95% interval and the rows it used (``n_used`` of the
    estimate itself, not the rows the plan started from)."""
    e = result.get("estimate")
    if not e:
        return say("claim_no_estimate", lang)
    return say(
        "claim_estimate",
        lang,
        value=_short(e.get("value")),
        low=_short(e.get("ci_low")),
        high=_short(e.get("ci_high")),
        n=_short(e.get("n_used")),
    )


def _claim_words(ws: Workspace, hid: str) -> str:
    """The claim in a few lines for the question: the statement of the hypothesis, the main
    result with its rows, the three states that stay apart (how the program ran, the verdict and
    the assessment) and whether two independent computations agreed. The 90% interval, the checks
    and the review points are in the stage report. Every word is from the plan or from code."""
    lang = ws.ctx.language
    hypothesis = hypothesis_of(plan_of(ws), hid) or {}
    found = _main_verdict(ws, hid)
    statement = _cut(hypothesis.get("statement", hid), _STATEMENT_MAX)
    head = say("claim_head", lang, hid=hid, statement=statement)
    if found is None:
        return head
    assessment = found.get("assessment") or {}
    result = handoff.all_results(ws).get(found["experiment_id"]) or {}
    return " ".join(
        [
            head,
            _estimate_line(result, lang),
            _three_states(found, assessment, lang),
            second_path_line(result, lang),
            say("claim_more", lang),
            say("claim_ask", lang),
        ]
    )


def _question(ws: Workspace, args: AcceptArgs) -> str:
    """What the researcher reads: what they decide, the claim in words from the plan and code, and
    what the agent asks them to weigh. What accepting records is the approving option's own words
    and stays in the background with the risk."""
    frame = CHECKPOINTS[ACCEPT_CLAIM].in_language(ws.ctx.language)
    explained, _ = fill_marks(ws, args.explanation.strip())
    words = _claim_words(ws, args.hypothesis_id)
    shown = "\n\n".join(part for part in (frame.decides, words, explained) if part)
    return with_background(shown, "\n".join(filter(None, (frame.if_approved, frame.risk))))


def _precheck(ws: Workspace, args: AcceptArgs) -> str | None:
    if found := violations(RULES, _Call(None, ws, args)):
        return "; ".join(problem for _, problem in found)
    if not args.explanation:
        return None
    if reason := words_refusal(ws, args.explanation):
        return reason
    if unresolved := fill_marks(ws, args.explanation)[1]:
        return f"{', '.join(unresolved)} names no number of a result: use a hypothesis of the plan"
    return None


def _ask(ctx: RunContext, ws: Workspace, args: AcceptArgs) -> Any:
    frame = CHECKPOINTS[ACCEPT_CLAIM].in_language(ws.ctx.language)
    return ctx.ask(
        _question(ws, args),
        [
            AskOption(id=APPROVE, label="Approve (recommended)", description=frame.if_approved),
            AskOption(
                id=REJECT, label="Reject", description=frame.otherwise or "Nothing is saved."
            ),
        ],
        APPROVE,
        frame.why,
        header=frame.header,
        action=ACCEPT_CLAIM,
        yours=frame.yours,
        counted=False,  # code asks, not the agent: it spends none of the agent's questions
        # the researcher accepts what they read: the claim and its numbers are never cut
        preserve_prompt=True,
    )


def _accept(ctx: RunContext, ws: Workspace, args: AcceptArgs) -> dict[str, Any]:
    if reason := _precheck(ws, args):
        return refuse(reason)
    answer = _ask(ctx, ws, args)
    if answer.by != "researcher":
        return refuse(
            "only the researcher accepts a claim, and no researcher answered; the claim stays "
            "open and the run ends with it as a gap, so finish without it"
        )
    sentence = answer.text.strip()
    if answer.option_id != APPROVE:
        if answer.option_id == REJECT:
            # the rejection is on the record: the claim stays open and the package says so
            entry = {
                "hypothesis_id": args.hypothesis_id,
                "accepted": False,
                "teach_back": sentence,
                "by": "user",
                "at": now(),
            }
            put(ws, REJECTED, [*listing(ws, REJECTED), entry], Actor.user, answer=answer)
        typed = f' and wrote: "{sentence}"' if sentence else ""
        return refuse(
            f"the researcher did not approve this{typed}; the claim stays open. Change your "
            "proposal to follow these words or leave the claim open"
        )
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
    put(ws, KEY, [*listing(ws, KEY), entry], Actor.user, answer=answer)
    # a sentence that says they had already seen data or results is their declaration, recorded
    # with their words after the lock; the locked plan, the verdict and the assessment stay as
    # they were
    told = statements.take(
        ctx,
        ws,
        sentence,
        statements.declarations_frame(names.ENGINE_KEY, lambda w: plan_of(w).decisions),
        f"teach_back:{args.hypothesis_id}",
    )
    observe("claim", [args.hypothesis_id])
    return {"ok": True, **entry, "still_open": open_hypotheses(ws), **told}


def accept_claim_tool(ws: Workspace) -> Tool[Any]:
    return Tool(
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
            ['{"hypothesis_id": "H1", "explanation": "..."}'],
        ),
        AcceptArgs,
        lambda ctx, args: _accept(ctx, ws, args),
        memo=False,
        mutates=True,
    )
