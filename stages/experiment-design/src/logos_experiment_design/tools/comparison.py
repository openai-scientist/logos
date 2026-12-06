"""ask_comparison: the researcher says, for each hypothesis with a categorical exposure, whom they
want to compare with whom.

The estimand is the researcher's own question, so the plan asks it in the words of a student and
code translates the reply into the exposure contrast. Code builds the two options from the
released levels of the exposure: the two largest groups, each in turn the group compared, and for
an ordered exposure whose levels are numbers, first, one step over every level (a trend that reads
every row). A numeric exposure and a plan with no such hypothesis get no question, because a
question with one real option decides nothing; a numeric exposure is compared per unit and the
approval text says so. The group of the estimand stays the agent's proposal and the approval text
shows it.

Only the researcher's recorded reply counts. A reply of "I don't know" and an auto answer keep the
agent's proposal. Code applies a mapped reply to the estimand and rebuilds the design; a reply
that code cannot read, or that conflicts with the estimand, keeps the proposal and is listed as a
finding. Nothing blocks: a question not asked is a gap the plan states."""

from __future__ import annotations

import re
from typing import Any

from logos_contract.actions import ActionGroup, ActionType, Presence
from logos_contract.artifacts.dataset import NUMERIC_MEASURES
from logos_contract.handoff_decisions import EXPOSURE_FORM
from logos_engine import AskOption, Tool
from logos_engine.answering import under_answer
from logos_engine.context import RunContext
from logos_engine.decisions import researcher_answer
from logos_engine.harness import (
    Ask,
    HarnessTool,
    QuestionRefused,
    Workspace,
    current_workspace,
    frame,
)
from logos_engine.harness.permissions import policy_for
from pydantic import BaseModel

from logos_experiment_design import ledger
from logos_experiment_design.programs import ordered_numbers
from logos_experiment_design.tools.common import decide_or_ask, refuse
from logos_experiment_design.tools.estimands import PER_UNIT, reapply_replies
from logos_experiment_design.tools.workbench_rules import PER_STEP
from logos_experiment_design.workbench import build
from logos_experiment_design.workspace import (
    hypotheses_of,
    shown_levels,
    variables_of,
)

#: The tool puts the questions itself and records only a researcher's reply, so the action passes
#: the pipeline without a question of its own: a second one would ask the same thing twice.
ASK_COMPARISON = ActionType(name="experiment_design.ask_comparison", group=ActionGroup.read_compute)
UNKNOWN = "unknown"
#: The words that join two levels in a reply typed in the researcher's own words.
_VERSUS = re.compile(
    r"^(?P<a>.+?)\s+(?:compared with|compared to|versus|vs\.?|against)\s+(?P<b>.+)$"
)
_UNKNOWN_OPTION = AskOption(
    id=UNKNOWN,
    label="I don't know: use the agent's proposal",
    description="The comparison the agent proposed stays and the plan says nobody confirmed it.",
)
ASKED = "Whom do you want to compare with whom?"
WHY = "Only you know whom you want to compare."


class ComparisonArgs(BaseModel):
    pass


def asked_hypotheses(ws: Workspace) -> list[dict[str, Any]]:
    """The hypotheses that get the question: a categorical exposure with at least two released
    levels, where the two orders of the pair are a real choice."""
    return [
        h
        for h in hypotheses_of(ws)
        if not _is_scale(ws, _exposure_of(h)) and len(_levels(ws, _exposure_of(h))) >= 2
    ]


def unanswered(ws: Workspace) -> list[str]:
    """The hypotheses that get the question and have no answer of the researcher in the ledger."""
    held = ledger.records(ws)
    return [
        h["id"]
        for h in asked_hypotheses(ws)
        if researcher_answer(held, EXPOSURE_FORM, h["id"]) is None
    ]


def _exposure_of(hypothesis: dict[str, Any]) -> str:
    return (hypothesis.get("exposure") or [""])[0]


def _is_scale(ws: Workspace, variable: str) -> bool:
    row = variables_of(ws).get(variable) or {}
    return row.get("type") == "numeric" and row.get("measure") in NUMERIC_MEASURES


def _levels(ws: Workspace, variable: str) -> list[str]:
    column = shown_levels(ws, variable) or {}
    return [str(level["label"]).strip() for level in column.get("levels") or []]


def _pairs(levels: list[str]) -> list[list[str]]:
    """The two choices of a categorical exposure: the two largest groups, each in turn the group
    compared. ``[reference, comparison]`` is the order the estimand takes."""
    first, second = levels[0], levels[1]
    return [[second, first], [first, second]]


def comparison_options(ws: Workspace, variable: str) -> list[AskOption]:
    """The pairs of the two largest groups and, for an ordered exposure whose levels are numbers,
    first the reading per step over every level, then the option to keep the agent's proposal."""
    steps = (
        [
            AskOption(
                id=PER_STEP,
                label=f"Per one step of {variable}, over every level",
                description=(
                    "Every row counts and the answer reads 'per one more step'. A pair of two "
                    "levels reads only the rows of those two levels and says one against the "
                    "other."
                ),
            )
        ]
        if ordered_numbers(ws, variable)
        else []
    )
    return [
        *steps,
        *(
            AskOption(
                id=f"pair_{i}",
                label=f"{pair[1]} compared with {pair[0]}",
                description=(
                    f"The study compares the rows with {variable} = {pair[1]} against the rows "
                    f"with {variable} = {pair[0]}."
                ),
            )
            # the question holds at most three options: with the per-step reading, one pair stays
            # and the other order is still named in the researcher's own words
            for i, pair in enumerate(_pairs(_levels(ws, variable))[: 1 if steps else 2])
        ),
        _UNKNOWN_OPTION,
    ]


def _comparison_question(hypothesis: dict[str, Any], variable: str, outcome: str) -> str:
    return frame(
        f"Whom do you want to compare with whom, for {hypothesis['id']}?",
        f"The hypothesis: {hypothesis['statement']} It looks at {variable} and {outcome}.",
        "Pick the comparison you care about. If you do not know, the agent's own proposal stays. "
        "The group the answer is about stays as the agent proposed it; you see it when you "
        "approve.",
        "Type your own words, such as 'A compared with B', to name two groups; code reads only "
        "the group names the data holds.",
        WHY,
    )


def _comparison_ask(ws: Workspace, hypothesis: dict[str, Any], variable: str) -> Ask:
    """The question of one hypothesis. The suggestion, to keep the agent's proposal, comes first."""
    *pairs, unknown = comparison_options(ws, variable)
    return Ask(
        header="Comparison",
        text=_comparison_question(hypothesis, variable, (hypothesis.get("outcome") or [""])[0]),
        options=(unknown, *pairs),
        recommended=UNKNOWN,
        why=WHY,
    )


def _read_comparison(
    ws: Workspace, variable: str, option_id: str, text: str
) -> tuple[Any, str | None]:
    """``(contrast, unread)``: the contrast the reply names, and why it could not be read."""
    if option_id == PER_STEP and ordered_numbers(ws, variable):
        return PER_UNIT, None
    if option_id.startswith("pair_"):
        pairs = _pairs(_levels(ws, variable))
        index = option_id.removeprefix("pair_")
        if index.isdigit() and int(index) < len(pairs):
            return pairs[int(index)], None
    if option_id == UNKNOWN or not text:
        return None, None
    found = _VERSUS.match(text.strip())
    levels = {label.lower(): label for label in _levels(ws, variable)}
    if found and found["a"].strip().lower() in levels and found["b"].strip().lower() in levels:
        comparison, reference = (levels[found[k].strip().lower()] for k in ("a", "b"))
        if comparison != reference:
            return [reference, comparison], None
    return None, f"the reply {text!r} does not name two levels of {variable}"


def _record(ctx: RunContext, args: ComparisonArgs) -> dict[str, Any]:
    ws = current_workspace()
    for h in hypotheses_of(ws):
        variable = _exposure_of(h)
        if not _is_scale(ws, variable) and shown_levels(ws, variable) is None:
            return refuse(
                f"the levels of {variable} ({h['id']}) are not known yet; call show_levels with "
                f"[{variable!r}] first, then ask_comparison"
            )
    held = ledger.records(ws)
    # an answer of the researcher stands wherever it was given; it is asked again only when they
    # objected to its record at the lock question
    kept = {
        h["id"]: found
        for h in asked_hypotheses(ws)
        if (found := researcher_answer(held, EXPOSURE_FORM, h["id"])) is not None
        and not ledger.objected(ws, EXPOSURE_FORM, h["id"])
    }
    todo = [h for h in asked_hypotheses(ws) if h["id"] not in kept]
    if todo and policy_for(ctx.request).presence is Presence.away:
        # nobody is there to answer: the agent's proposals stand and the plan states the gap
        ctx.assume(ASKED, [], "", "the researcher is away")
        return {"ok": True, "status": "not_confirmed", "from": _sources(kept)}
    asked: list[str] = []
    for h in todo:
        variable = _exposure_of(h)
        # The lock waits for this question, so the limit on an agent's own questions never applies.
        try:
            said = decide_or_ask(
                ctx,
                f"{EXPOSURE_FORM}:{h['id']}",
                lambda ws, h=h, variable=variable: _comparison_ask(ws, h, variable),
                ("estimands",),
                why="The agent's own comparison stands and the plan states it at the lock; type "
                "another pair, such as 'A compared with B', at the lock note to change it.",
                fact=(EXPOSURE_FORM, h["id"]),
            )
        except QuestionRefused as exc:
            return refuse(str(exc))
        if said.by != "researcher":
            continue
        asked.append(h["id"])
        contrast, why = _read_comparison(ws, variable, said.option_id, said.text.strip())
        known = said.option_id != UNKNOWN and bool(said.text.strip() or contrast)
        with under_answer(said.ref(f"{EXPOSURE_FORM}:{h['id']}")):
            ledger.write(
                ws,
                kind=EXPOSURE_FORM,
                subject=h["id"],
                value={"variable": variable, "contrast": contrast, "unread": [why] if why else []}
                if known
                else None,
                by="researcher",
                reason=(said.text.strip() or said.label) if known else "not known",
                evidence_refs=[f"said:{EXPOSURE_FORM}:{h['id']}", *ledger.pair_ref(h)],
            )
        ledger.settle_objection(ws, EXPOSURE_FORM, h["id"])
    reapply_replies(ws)
    # code builds the designs from the reply: each one is built again
    for h in hypotheses_of(ws):
        if h["id"] in asked and ledger.comparison_reply(ws, h["id"]).get("contrast"):
            build.rebuild(ctx, ws, h)
    answered = [*kept, *asked]
    return {
        "ok": True,
        "status": "researcher" if answered else "not_confirmed",
        "from": _sources(
            {**kept, **{i: researcher_answer(ledger.records(ws), EXPOSURE_FORM, i) for i in asked}}
        ),
    }


def _sources(answers: dict[str, Any]) -> dict[str, list[str]]:
    """Where each answer was given, by hypothesis: the evidence its record names."""
    return {hid: list(found.evidence_refs) for hid, found in answers.items() if found is not None}


def comparison_tools() -> list[HarnessTool]:
    return [
        HarnessTool(
            Tool(
                "ask_comparison",
                "Ask the researcher, for each hypothesis with a categorical exposure, whom they "
                "want to compare with whom, and record their replies. You pass no text: your own "
                "reading is never the reply. Call it once, after show_levels; code applies a reply "
                "it can read to the contrast of your estimand and rebuilds the design, and a "
                "reply of I don't know keeps your proposal.",
                ComparisonArgs,
                _record,
                mutates=True,
            ),
            ASK_COMPARISON.name,
        )
    ]
