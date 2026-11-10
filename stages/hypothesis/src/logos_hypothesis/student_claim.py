"""The claim a student states before the review: a topic, a question and why it matters, in the
student's own words, and an outcome column, an exposure column and a direction, all from the
dictionary. The question is asked once, before the agent drafts and so before the review proposes
anything; it never blocks (a skip, an away researcher and an auto run go on with no claim). Code
checks the three words-parts by structure only (each is non-empty), never by meaning. Code, not a
model, turns the answer into the first hypothesis, with origin student. No step drops it; a check
it fails is a known gap on its record, shown in the selection question."""

from __future__ import annotations

from typing import Any

from logos_contract.actions import CATALOGUE, ActionGroup, ActionType, Presence
from logos_contract.artifacts.evidence import claim_key
from logos_engine import Tool
from logos_engine.context import AskOption, RunContext
from logos_engine.harness import Actor, HarnessTool, Workspace, current_workspace
from logos_engine.harness.actions import MAX_REFUSALS
from logos_engine.harness.checkpoint import render
from logos_engine.harness.permissions import policy_for
from pydantic import BaseModel

from logos_hypothesis.checkpoints import CHECKPOINTS
from logos_hypothesis.evidence.models import Protocol
from logos_hypothesis.hypotheses import (
    DIRECTION_WORDS,
    STUDENT,
    _column_risks,
    _dictionary,
    _hypotheses,
    known_gaps,
    student_ids,
)

STATE_CLAIM = CATALOGUE["hypothesis.state_claim"]
RECORD_CLAIM = ActionType(name="hypothesis.record_claim", group=ActionGroup.read_compute)
#: The workspace object that holds the answer: ``status`` is stated, skipped or refused.
KEY = "student_claim"
STATE, SKIP = "state", "skip"
_OPTIONS = [
    AskOption(id=STATE, label="State a claim"),
    AskOption(id=SKIP, label="Skip: let the review propose the claims"),
]
_WHY = (
    "A claim stated before the review is fixed in advance. You may skip it; the run never waits "
    "for a claim."
)
#: The three parts of the question in the student's words: the topic, the question and why it
#: matters. The answer is free text, so code checks only that each part is there.
QUESTION_PARTS = ("topic", "question", "why")
#: The most column names the question lists; the rest are counted.
_SHOWN_COLUMNS = 60
RECORD_TOOL = "record_student_claim"


def question(dictionary: dict[str, dict[str, Any]], refusal: str = "") -> str:
    """The question in the frame of a decision. The columns come from the dictionary by code."""
    names = list(dictionary)
    shown = ", ".join(names[:_SHOWN_COLUMNS])
    if (more := len(names) - _SHOWN_COLUMNS) > 0:
        shown += f", and {more} more"
    directions = "; ".join(f"{key} ({words})" for key, words in DIRECTION_WORDS.items())
    content = (
        (f"Your last answer was refused: {refusal}. " if refusal else "")
        + f"The dataset has {len(names)} columns: {shown}. To state a claim, choose State a "
        "claim and send six answers: topic (what the study is about), question (what you want "
        "to know), why (why it matters), outcome (a column), exposure (a column) and direction "
        f"({directions})."
    )
    return render(CHECKPOINTS[STATE_CLAIM.name], content)


def claim_refusal(claim: dict[str, Any], dictionary: dict[str, dict[str, Any]]) -> str | None:
    """Why an answer is not a claim, or None. Only an empty part of the question, a column that is
    not in the dictionary and a direction the hypothesis record does not know are refused; the
    checks of a hypothesis judge the rest."""
    for part in QUESTION_PARTS:
        text = claim.get(part)
        if not isinstance(text, str) or not text.strip():
            return f"the {part} of the question is missing"
    for part in ("outcome", "exposure"):
        column = claim.get(part)
        if not isinstance(column, str) or not column.strip():
            return f"the {part} column is missing"
        if column not in dictionary:
            return f"{column!r} is not a column of the dataset dictionary"
    if claim.get("direction") not in DIRECTION_WORDS:
        return f"the direction must be one of {', '.join(DIRECTION_WORDS)}"
    return None


def ask_claim(ctx: RunContext, ws: Workspace) -> None:
    """Ask for the claim once. It runs in the prelude, off the event loop, as a question does."""
    snapshot = ws.get("snapshot")
    dictionary = _dictionary(snapshot) if snapshot is not None else {}
    if not dictionary:
        return
    if policy_for(ctx.request).presence is Presence.away:
        # nobody is there to answer: go on with no claim and record that it was assumed
        ctx.assume(
            "Does the student state a claim before the review?",
            [o.label for o in _OPTIONS],
            _OPTIONS[1].label,
            "the researcher is away",
        )
        ws.put(KEY, {"status": "skipped", "reason": "the researcher is away"}, Actor.code)
        return
    refusal = ""
    for _ in range(MAX_REFUSALS + 1):
        answer = ctx.ask(question(dictionary, refusal), _OPTIONS, SKIP, _WHY, counted=False)
        if answer.by != "researcher" or answer.option_id != STATE:
            ws.put(KEY, {"status": "skipped", "reason": "no claim stated"}, Actor.code)
            return
        claim = {
            k: answer.params.get(k) for k in (*QUESTION_PARTS, "outcome", "exposure", "direction")
        }
        claim = {
            k: v.strip() if k in QUESTION_PARTS and isinstance(v, str) else v
            for k, v in claim.items()
        }
        if (refusal := claim_refusal(claim, dictionary)) is None:
            ws.put(KEY, {"status": "stated", **claim}, Actor.user)
            return
    ws.put(KEY, {"status": "refused", "reason": refusal}, Actor.code)


# -- the hypothesis record ----------------------------------------------------------------------


def _cell_keys(ws: Workspace, protocol: Protocol | None, exposure: str, outcome: str):
    """The concept keys of the map cell whose concepts list both columns, else None."""
    if protocol is None:
        return None
    cells = (ws.get("evidence_map") or {}).get("cells") or []
    for e in protocol.exposures:
        for o in protocol.outcomes:
            listed = exposure in e.columns and outcome in o.columns
            if listed and any(c["exposure"] == e.key and c["outcome"] == o.key for c in cells):
                return e.key, o.key
    return None


def _falsify(direction: str) -> dict[str, Any]:
    """What would show the claim wrong, from its direction alone. The margin of "no meaningful
    difference" is the design stage's, so that zone stays open."""
    text = {
        "> 0": "The claim is wrong if the effect is zero or below zero.",
        "< 0": "The claim is wrong if the effect is zero or above zero.",
        "!= 0": "The claim is wrong if the effect is zero.",
        "≈ 0": "The claim is wrong if the effect is larger than the smallest effect of interest, "
        "which the design stage sets.",
    }[direction]
    zone: list[float | None] = {
        "> 0": [None, 0.0],
        "< 0": [0.0, None],
        "!= 0": [0.0, 0.0],
        "≈ 0": [None, None],
    }[direction]
    return {"text": text, "zone": zone, "unit": "the unit of the effect set at design"}


def student_hypothesis(ws: Workspace, claim: dict[str, Any]) -> dict[str, Any]:
    """The first hypothesis from the student's claim. Code writes every field. It cites no card and
    names no confounder, since nothing in the literature backs it yet: those checks fail and stay
    as known gaps."""
    exposure, outcome, direction = claim["exposure"], claim["outcome"], claim["direction"]
    raw = ws.get("protocol")
    protocol = Protocol.model_validate(raw) if raw else None
    exposure_key, outcome_key = _cell_keys(ws, protocol, exposure, outcome) or (exposure, outcome)
    stored: dict[str, Any] = {
        "id": f"H{len(_hypotheses(ws)) + 1}",
        "origin": STUDENT,
        "statement": (
            f"Stated by the student: exposure {exposure}, outcome {outcome}; expects "
            f"{DIRECTION_WORDS[direction]}."
        ),
        "claim_type": "association",
        "exposure": exposure_key,
        "outcome": outcome_key,
        "card_ids": [],
        "variables": {"exposure": [exposure], "outcome": [outcome], "covariates": []},
        "draft_estimand": {
            "population": protocol.peco.population if protocol else "",
            "exposure_contrast": f"a difference in {exposure}",
            "outcome": outcome,
            "summary_measure": "set in the design stage",
        },
        "prediction": direction,
        "falsify": _falsify(direction),
        "confounders": [],
        "constructs": [],
        "contribution_type": "user_defined",
        "claim_key": claim_key([exposure_key], [outcome_key], direction),
        "prior_effect_range": None,
        "evidence_trail": [
            {"cell": {"exposure": exposure_key, "outcome": outcome_key}, "card_ids": []}
        ],
        "prior_art": None,
    }
    _column_risks(ws, stored, user=True)  # the student is never sent back; the risks are shown
    return stored


class _NoArgs(BaseModel):
    pass


def claim_call(ws: Workspace) -> tuple[str, BaseModel] | None:
    """The call that stores the student's claim, once the evidence map exists and before the agent
    proposes: its cell can then be found and it takes the first id."""
    claim = ws.get(KEY)
    if not claim or claim.get("status") != "stated" or ws.get("evidence_map") is None:
        return None
    return None if student_ids(ws) else (RECORD_TOOL, _NoArgs())


def _record(ctx: RunContext, args: _NoArgs) -> dict[str, Any]:
    ws = current_workspace()
    claim = ws.get(KEY)
    if not claim or claim.get("status") != "stated":
        return {"error": "the student stated no claim"}
    if student_ids(ws):
        return {"error": "the student's claim is stored already"}
    stored = student_hypothesis(ws, claim)
    ws.put("hypotheses", [*_hypotheses(ws), stored], Actor.code)
    known_gaps(ws)
    return {"id": stored["id"], "claim_key": stored["claim_key"]}


def student_tools() -> list[HarnessTool]:
    return [
        HarnessTool(
            Tool(
                RECORD_TOOL,
                "Store the claim the student stated as a hypothesis with origin student. Code "
                "calls it; you do not.",
                _NoArgs,
                _record,
                mutates=True,
            ),
            RECORD_CLAIM.name,
        )
    ]
