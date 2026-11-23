"""The claim a student states before the review: a topic, a question and why it matters, in the
student's own words, and an outcome column, an exposure column and a direction, all from the
dictionary. The question is asked once, before the agent drafts and so before the review proposes
anything; it never blocks (a skip, an away researcher and an auto run go on with no claim). Code
checks the three words-parts by structure only (each is non-empty), never by meaning. Code, not a
model, turns the answer into the first hypothesis, with origin student. No step drops it; a check
it fails is a known gap on its record, shown in the selection question."""

from __future__ import annotations

import json
from typing import Any, Literal

from logos_contract.actions import CATALOGUE, ActionGroup, ActionType, Presence
from logos_contract.artifacts.evidence import claim_key, pair_key
from logos_contract.handoff_decisions import CLAIM_PART
from logos_contract.words import DIRECTION_WORDS
from logos_engine import Tool
from logos_engine.context import AskOption, RunContext
from logos_engine.harness import Actor, HarnessTool, Workspace, current_workspace
from logos_engine.harness.actions import MAX_REFUSALS
from logos_engine.harness.checkpoint import render
from logos_engine.harness.permissions import policy_for
from logos_engine.i18n import add_words
from pydantic import BaseModel, Field

from logos_hypothesis import earlier, ledger
from logos_hypothesis.checkpoints import CHECKPOINTS
from logos_hypothesis.evidence.models import Protocol
from logos_hypothesis.falsification import falsification, sesoi_suggestion
from logos_hypothesis.hypotheses import (
    STUDENT,
    _column_risks,
    _hypotheses,
    known_gaps,
    student_ids,
    unread_ids,
)
from logos_hypothesis.snapshot_view import dictionary as dictionary_rows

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
#: What opens the parts of the claim already decided at the data step, and how to change one.
DECIDED_HEAD = "Already decided at the data step, so not asked again"
DECIDED_EDIT = "Type a value for any of them to replace it."
add_words(
    "vi",
    phrases={
        DECIDED_HEAD: "Đã quyết ở bước dữ liệu, nên không hỏi lại",
        DECIDED_EDIT: "Gõ giá trị khác cho phần nào để thay phần đó.",
    },
)


def decided_pair(snapshot: dict[str, Any] | None, dictionary: dict[str, Any]) -> dict[str, str]:
    """The exposure and outcome columns the researcher confirmed at the data step, as
    ``{"exposure": ..., "outcome": ...}``; empty unless the question map holds one of each, both
    confirmed by the researcher and both in the dictionary."""
    found: dict[str, set[str]] = {"exposure": set(), "outcome": set()}
    for row in (snapshot or {}).get("question_map") or []:
        kind, column = row.get("kind"), row.get("column")
        if kind in found and column and row.get("coverage_by") == "researcher":
            found[kind].add(str(column))
    if all(len(columns) == 1 for columns in found.values()):
        pair = {kind: next(iter(columns)) for kind, columns in found.items()}
        if all(column in dictionary for column in pair.values()):
            return pair
    return {}


def decided_words(snapshot: dict[str, Any] | None) -> dict[str, str]:
    """The parts of the claim the researcher already said in their own words at the data step:
    the question as they typed it (the root question of the ledger, else the question the
    confirmed question map carries). Only verbatim words; no part is written from the agent's."""
    entries = [
        e
        for e in (snapshot or {}).get("ledger") or []
        if e.get("kind") == "question" and e.get("by") == "researcher"
    ]
    typed = next((str(e.get("quote") or e.get("value") or "") for e in entries), "")
    if not typed.strip():
        typed = next(
            (
                str(r["question"])
                for r in (snapshot or {}).get("question_map") or []
                if r.get("coverage_by") == "researcher" and str(r.get("question") or "").strip()
            ),
            "",
        )
    return {"question": " ".join(typed.split())} if typed.strip() else {}


def decided_of(snapshot: dict[str, Any] | None, dictionary: dict[str, Any]) -> dict[str, str]:
    """Everything of the claim decided at the data step: the pair of columns and the question."""
    return {**decided_words(snapshot), **decided_pair(snapshot, dictionary)}


def question(
    dictionary: dict[str, dict[str, Any]],
    refusal: str = "",
    before: str = "",
    decided: dict[str, str] | None = None,
) -> str:
    """The question in the frame of a decision. The columns come from the dictionary by code;
    ``before`` is the researcher's earlier answer when it is asked again so they can change it.
    ``decided`` holds the exposure and outcome the researcher confirmed at the data step: they are
    stated as decided and not asked again."""
    names = list(dictionary)
    shown = ", ".join(names[:_SHOWN_COLUMNS])
    if (more := len(names) - _SHOWN_COLUMNS) > 0:
        shown += f", and {more} more"
    directions = "; ".join(f"{key} ({words})" for key, words in DIRECTION_WORDS.items())
    decided = decided or {}
    parts = {
        "topic": "topic (what the study is about)",
        "question": "question (what you want to know)",
        "why": "why (why it matters)",
        "outcome": "outcome (a column)",
        "exposure": "exposure (a column)",
        "direction": f"direction ({directions})",
    }
    left = [words for part, words in parts.items() if part not in decided]
    number = {1: "one answer", 2: "two answers", 3: "three answers", 4: "four answers"}.get(
        len(left), f"{len(left)} answers"
    )
    asked = f"send {number}: {', '.join(left[:-1])} and {left[-1]}." if len(left) > 1 else (
        f"send {number}: {left[0]}."
    )
    if decided:
        # each decided part is shown with the researcher's own words, and a value typed in its
        # place replaces it
        said = "; ".join(f"{part} {value!r}" for part, value in decided.items())
        asked += f" {DECIDED_HEAD}: {said}. {DECIDED_EDIT}"
    content = (
        (f"Your last answer was refused: {refusal}. " if refusal else "")
        + (f"{before} It is asked again so you can keep it or change it. " if before else "")
        + f"The dataset has {len(names)} columns: {shown}. To state a claim, choose State a "
        f"claim and {asked}"
    )
    return render(CHECKPOINTS[STATE_CLAIM.name], content, approve=_OPTIONS[0].label)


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


def claim_word(claim: dict[str, Any]) -> str:
    """The stated claim as the word the project keeps: its six parts, so a later run can use it."""
    parts = (*QUESTION_PARTS, "outcome", "exposure", "direction")
    return json.dumps({k: claim[k] for k in parts}, sort_keys=True, ensure_ascii=False)


def claim_words(claim: dict[str, Any]) -> str:
    """The stated claim in a few words."""
    return (
        f"exposure {claim['exposure']}, outcome {claim['outcome']}, expects "
        f"{DIRECTION_WORDS.get(claim['direction'], claim['direction'])}"
    )


#: The words of a skipped claim, as the researcher reads it back.
SKIPPED_WORDS = "no claim stated (you skipped it)"


def _carried(ctx: RunContext, ws: Workspace, dictionary: dict[str, dict[str, Any]]) -> bool:
    """Use the researcher's earlier answer to the same research question on this file in place of
    the question; False when there is none or it no longer fits the dictionary."""
    found = earlier.earlier_answer(ctx, ws, earlier.CLAIM_TOPIC)
    if found is None:
        return False
    if found.word == SKIP:
        ws.put(KEY, {"status": "skipped", "reason": "your earlier answer: no claim"}, Actor.code)
        earlier.note_carried(ctx, ws, earlier.CLAIM_TOPIC, found, SKIPPED_WORDS)
        return True
    try:
        claim = json.loads(found.word)
    except ValueError:
        return False
    if not isinstance(claim, dict) or claim_refusal(claim, dictionary) is not None:
        return False
    ws.put(KEY, {"status": "stated", **claim}, Actor.user)
    earlier.note_carried(ctx, ws, earlier.CLAIM_TOPIC, found, claim_words(claim))
    return True


def _take(
    ctx: RunContext,
    ws: Workspace,
    answer: Any,
    dictionary: dict[str, dict[str, Any]],
    decided: dict[str, str] | None = None,
) -> str | None:
    """Store one answer and keep the researcher's own for later runs; the reason when the claim
    is refused, else None. The exposure and outcome decided at the data step are the claim's."""
    if answer.by != "researcher" or answer.option_id != STATE:
        if answer.by == "researcher" and answer.option_id == SKIP:
            earlier.keep(ctx, ws, earlier.CLAIM_TOPIC, SKIP)
        ws.put(KEY, {"status": "skipped", "reason": "no claim stated"}, Actor.code)
        return None
    claim = {k: answer.params.get(k) for k in (*QUESTION_PARTS, "outcome", "exposure", "direction")}
    # a part the researcher typed replaces what was decided at the data step
    prefilled = set()
    for part, said in (decided or {}).items():
        if not str(claim.get(part) or "").strip():
            claim[part] = said
            prefilled.add(part)
    claim = {
        k: v.strip() if k in QUESTION_PARTS and isinstance(v, str) else v for k, v in claim.items()
    }
    if (refusal := claim_refusal(claim, dictionary)) is None:
        ws.put(KEY, {"status": "stated", **claim}, Actor.user)
        earlier.keep(ctx, ws, earlier.CLAIM_TOPIC, claim_word(claim))
        record_parts(ws, claim, prefilled)
    return refusal


#: The parts of the student's claim that are recorded: the question, the exposure, the outcome.
RECORDED_PARTS = ("question", "exposure", "outcome")


def _source(snapshot: dict[str, Any], part: str, value: str) -> tuple[list[str], str]:
    """The data-step record a prefilled ``part`` came from: its reference and the words it
    rests on. The question is the ledger entry the researcher's own words are in; a column is
    the researcher's confirmed ``question_column`` record, with the requirement it answers."""
    if part == "question":
        for e in snapshot.get("ledger") or []:
            said = " ".join(str(e.get("quote") or e.get("value") or "").split())
            if e.get("kind") == "question" and e.get("by") == "researcher" and said == value:
                return [f"ledger:{e['id']}"], value
        return ["question_map:question"], value
    for d in snapshot.get("decisions") or []:
        found = d.get("value") if isinstance(d.get("value"), dict) else {}
        if (
            d.get("kind") == "question_column"
            and d.get("by") == "researcher"
            and str(d.get("subject", "")).startswith(f"{part}:")
            and found.get("column") == value
        ):
            return [f"decision:{d['id']}"], str(d["subject"]).partition(":")[2]
    return [], ""


def record_parts(ws: Workspace, claim: dict[str, Any], prefilled: set[str]) -> None:
    """Record the question, the exposure and the outcome of the claim, each by the researcher.
    A part taken from the data step cites the record and the words it came from; a part the
    researcher typed holds their own words, with no source."""
    snapshot = ws.get("snapshot") or {}
    for part in RECORDED_PARTS:
        value = str(claim[part])
        refs, quote = _source(snapshot, part, value) if part in prefilled else ([], "")
        ledger.note(
            ws,
            kind=CLAIM_PART,
            subject=part,
            value=value,
            by="researcher",
            reason=(
                f"decided at the data step: {quote!r}"
                if refs
                else "typed by the researcher in the claim question"
            ),
            evidence_refs=refs,
        )


def ask_claim(ctx: RunContext, ws: Workspace) -> None:
    """Ask for the claim once, unless the researcher answered the same research question on this
    file before. It runs in the prelude, off the event loop, as a question does."""
    snapshot = ws.get("snapshot")
    dictionary = dictionary_rows(snapshot) if snapshot is not None else {}
    if not dictionary or _carried(ctx, ws, dictionary):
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
    decided = decided_of(snapshot, dictionary)
    for _ in range(MAX_REFUSALS + 1):
        asked = question(dictionary, refusal, decided=decided)
        answer = ctx.ask(asked, _OPTIONS, SKIP, _WHY, counted=False, yours=True)
        if (refusal := _take(ctx, ws, answer, dictionary, decided)) is None:
            return
    ws.put(KEY, {"status": "refused", "reason": refusal}, Actor.code)


async def ask_claim_again(ctx: RunContext, ws: Workspace, before: str) -> None:
    """Put the question again because the researcher said to change the earlier answer, shown as
    ``before``."""
    snapshot = ws.get("snapshot")
    dictionary = dictionary_rows(snapshot) if snapshot is not None else {}
    refusal = ""
    decided = decided_of(snapshot, dictionary)
    for _ in range(MAX_REFUSALS + 1):
        asked = question(dictionary, refusal, before, decided)
        answer = await ctx.ask_async(asked, _OPTIONS, SKIP, _WHY, counted=False, yours=True)
        if (refusal := _take(ctx, ws, answer, dictionary, decided)) is None:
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


#: What the trail of a student's hypothesis calls the cards of its cell: they are the evidence the
#: map holds on the pair the student chose, not a study of the student's own direction.
ON_THIS_GAP = "evidence on this gap"


def _cell_cards(ws: Workspace, keys: tuple[str, str]) -> list[str]:
    """The cards of the map cell of ``keys``."""
    cells = (ws.get("evidence_map") or {}).get("cells") or []
    cell = next((c for c in cells if (c["exposure"], c["outcome"]) == keys), None)
    return list((cell or {}).get("card_ids") or [])


def student_hypothesis(ws: Workspace, claim: dict[str, Any]) -> dict[str, Any]:
    """The first hypothesis from the student's claim. Code writes every field. It cites the cards of
    the map cell that holds the student's pair, labelled as evidence on that gap, and names no
    confounder, since nothing in the literature backs the claim itself yet: a check on its cards
    that fails stays a known gap."""
    exposure, outcome, direction = claim["exposure"], claim["outcome"], claim["direction"]
    claim_type = claim.get("claim_type") or "association"
    raw = ws.get("protocol")
    protocol = Protocol.model_validate(raw) if raw else None
    exposure_key, outcome_key = _cell_keys(ws, protocol, exposure, outcome) or (exposure, outcome)
    cards = _cell_cards(ws, (exposure_key, outcome_key))
    stored: dict[str, Any] = {
        "id": f"H{len(_hypotheses(ws)) + 1}",
        "origin": STUDENT,
        "statement": (
            f"Stated by the student: exposure {exposure}, outcome {outcome}; expects "
            f"{DIRECTION_WORDS[direction]}."
        ),
        "claim_type": claim_type,
        "exposure": exposure_key,
        "outcome": outcome_key,
        "card_ids": cards,
        "variables": {"exposure": [exposure], "outcome": [outcome], "covariates": []},
        "draft_estimand": {
            "population": protocol.peco.population if protocol else "",
            "exposure_contrast": f"a difference in {exposure}",
            "outcome": outcome,
            "summary_measure": "set in the design stage",
            # what the student wrote, kept as typed: the design stage reads the question from it
            "student_quote": str(claim["question"]),
        },
        "prediction": direction,
        "falsify": falsification(direction, [exposure], [outcome], causal=claim_type == "causal"),
        "confounders": [],
        "constructs": [],
        "contribution_type": "user_defined",
        "claim_key": claim_key([exposure_key], [outcome_key], direction),
        "pair_key": pair_key([exposure], [outcome]),
        "prior_effect_range": None,
        "sesoi_suggestion": sesoi_suggestion(None),
        "evidence_trail": [
            {
                "cell": {"exposure": exposure_key, "outcome": outcome_key},
                "card_ids": cards,
                "label": ON_THIS_GAP,
            }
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
    with ws.exclusive():
        ws.put("hypotheses", [*_hypotheses(ws), stored], Actor.code)
    ledger.record_hypothesis(ws, stored, "researcher")  # the student stated it
    known_gaps(ws)
    return {"id": stored["id"], "claim_key": stored["claim_key"]}


READ_TOOL = "read_student_claim"


class ReadArgs(BaseModel):
    question_kind: Literal["describe", "compare", "associate", "effect"] = Field(
        description="What the student's question asks, read from their words: describe, compare, "
        "associate or effect."
    )
    kind_reason: str = Field(
        default="", description="Why the question is that kind, in one sentence citing its words."
    )
    assignment_refs: list[str] = Field(
        default_factory=list,
        description="For an effect question: the passages (passage:...) of the documents that "
        "state the exposure was assigned at random, by a lottery, a random draw or a coin flip. "
        "Leave empty when people chose, or no document says how it was assigned.",
    )
    assignment_quote: str = Field(
        default="",
        description="The words of one cited passage, copied exactly, that say the exposure was "
        "assigned at random. A quote code does not find in the passage identifies nothing until "
        "the researcher confirms it.",
    )


def _read(ctx: RunContext, args: ReadArgs) -> dict[str, Any]:
    ws = current_workspace()
    found = [h for h in _hypotheses(ws) if h["id"] in unread_ids(ws)]
    if not found:
        return {"error": "the student's claim is read already, or there is none"}
    first = found[0]
    if refusal := ledger.reading_refusal(
        ws, args.question_kind, first.get("claim_type") or "association", args.assignment_refs
    ):
        return {"error": refusal}
    reading = {
        "question_kind": args.question_kind,
        "kind_reason": args.kind_reason.strip(),
        "assignment_refs": list(args.assignment_refs),
        "assignment_quote": args.assignment_quote.strip(),
    }
    ledger.record_kind(ws, {**first, **reading}, "agent")
    return {"id": first["id"], "question_kind": args.question_kind}


def student_tools() -> list[HarnessTool]:
    return [
        HarnessTool(
            Tool(
                READ_TOOL,
                "Record what the student's question asks (describe, compare, associate or "
                "effect) and, for an effect question, the passage that says how the exposure was "
                "assigned. Read the student's question and the documents first.",
                ReadArgs,
                _read,
                mutates=True,
            ),
            RECORD_CLAIM.name,
        ),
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
