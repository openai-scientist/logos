"""The claim a student states before the review: a topic, a question and why it matters, in the
student's own words, and an outcome column, an exposure column and a direction, all from the
dictionary. The question is asked once, before the agent drafts and so before the review proposes
anything; it never blocks (a skip, an away researcher and an auto run go on with no claim). Code
checks the three words-parts by structure only (each is non-empty), never by meaning. Code, not a
model, turns the answer into the first hypothesis, with origin student. No step drops it; a check
it fails is a known gap on its record, shown in the selection question."""

from __future__ import annotations

import hashlib
import json
from typing import Any, Literal

from logos_contract import InteractionMode
from logos_contract.actions import CATALOGUE, ActionGroup, ActionType, Presence
from logos_contract.artifacts.evidence import claim_key, pair_key
from logos_contract.handoff_decisions import CLAIM_PART
from logos_contract.language import NAMES
from logos_contract.words import DIRECTION_WORDS
from logos_engine import Tool
from logos_engine.agent import Finish
from logos_engine.answering import under_answer
from logos_engine.context import OTHER_OPTION, AskOption, RunContext
from logos_engine.harness import Actor, HarnessTool, Workspace, current_workspace
from logos_engine.harness.actions import MAX_REFUSALS
from logos_engine.harness.alternatives import chosen_key, options_of, plain_words
from logos_engine.harness.calls import CallSpec, call, call_blocking
from logos_engine.harness.checkpoint import render
from logos_engine.harness.permissions import policy_for
from logos_engine.harness.stage_review import RECOMMENDED_MARK
from logos_engine.i18n import add_words
from pydantic import BaseModel, Field

from logos_hypothesis import earlier, ledger
from logos_hypothesis.checkpoints import CHECKPOINTS
from logos_hypothesis.evidence.evidence_map import _card_direction, _planned_on_good_side
from logos_hypothesis.evidence.models import Appraisal, Card, Effect, Protocol
from logos_hypothesis.falsification import falsification, sesoi_suggestion
from logos_hypothesis.hypotheses import (
    PROPOSED,
    STUDENT,
    _column_risks,
    _hypotheses,
    falling_is_good,
    known_gaps,
    researcher_claim,
    student_ids,
    unread_ids,
)
from logos_hypothesis.snapshot_view import dictionary as dictionary_rows

STATE_CLAIM = CATALOGUE["hypothesis.state_claim"]
RECORD_CLAIM = ActionType(name="hypothesis.record_claim", group=ActionGroup.read_compute)
ATTACH_EVIDENCE = ActionType(name="hypothesis.attach_evidence", group=ActionGroup.content_judgment)
#: The workspace object that holds the answer: ``status`` is stated, skipped or refused.
KEY = "student_claim"
STATE, SKIP = "state", "skip"
_OPTIONS = [
    AskOption(id=STATE, label="State a claim"),
    AskOption(id=SKIP, label="Skip: let the review propose the claims"),
]
#: In light mode the run waits for this answer, so the words say what the answer fixes, not that
#: nothing waits.
_WHY = (
    "A claim stated before the review is fixed in advance and tested as stated. You may skip it "
    "and let the review propose the claims."
)
#: The proposal offers no skip: approving, a direction or the researcher's own words.
_PROPOSED_WHY = (
    "A hypothesis you approve now is fixed in advance, before the review, and tested as stated."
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
#: The ask that proposes the claim in the student's words, and what each answer does.
PROPOSED_HEAD = "The hypothesis the review proposes from what you said:"
PROPOSED_TAIL = "Do you want to test it?"
_YES_LABEL = "Yes, that is it"
_YES_DOES = "You approve this hypothesis; the review takes it first."
_DIRECTION_LABELS = {
    "> 0": "Higher instead",
    "< 0": "Lower instead",
    "!= 0": "Only ask if they differ",
    "≈ 0": "No difference",
}
_DIRECTION_ORDER = ("> 0", "< 0", "!= 0", "≈ 0")
PROPOSED_HEADER = "Hypothesis"
add_words(
    "vi",
    phrases={
        DECIDED_HEAD: "Đã quyết ở bước dữ liệu, nên không hỏi lại",
        DECIDED_EDIT: "Gõ giá trị khác cho phần nào để thay phần đó.",
        PROPOSED_HEAD: "Giả thuyết mà bước rà soát đề xuất từ điều em nói:",
        PROPOSED_TAIL: "Em có muốn kiểm tra giả thuyết này không?",
        f"{_YES_LABEL}{RECOMMENDED_MARK}": "Đúng vậy (khuyến nghị)",
        _YES_DOES: "Bạn chấp thuận giả thuyết này; bước rà soát lấy nó làm giả thuyết đầu tiên.",
        _DIRECTION_LABELS["> 0"]: "Ngược lại (cao hơn)",
        _DIRECTION_LABELS["< 0"]: "Ngược lại (thấp hơn)",
        _DIRECTION_LABELS["!= 0"]: "Chỉ hỏi có khác biệt",
        _DIRECTION_LABELS["≈ 0"]: "Không khác biệt",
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
    language: str = "en",
) -> str:
    """The question in the frame of a decision. The columns come from the dictionary by code;
    ``before`` is the researcher's earlier answer when it is asked again so they can change it.
    ``decided`` holds the exposure and outcome the researcher confirmed at the data step: they are
    stated as decided and not asked again."""
    names = list(dictionary)
    decided = decided or {}
    # the columns are listed only when the student must type one: a pair decided at the data
    # step needs none
    typed_pair = not {"exposure", "outcome"} <= decided.keys()
    shown = ", ".join(names[:_SHOWN_COLUMNS] if typed_pair else [])
    if typed_pair and (more := len(names) - _SHOWN_COLUMNS) > 0:
        shown += f", and {more} more"
    directions = "; ".join(f"{key} ({words})" for key, words in DIRECTION_WORDS.items())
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
    asked = (
        f"send {number}: {', '.join(left[:-1])} and {left[-1]}."
        if len(left) > 1
        else (f"send {number}: {left[0]}.")
    )
    if decided:
        # each decided part is shown with the researcher's own words, and a value typed in its
        # place replaces it
        # (the question is not printed again: the student wrote it)
        said = "; ".join(f"{part} {v!r}" for part, v in decided.items() if part != "question")
        asked += f" {DECIDED_HEAD}: {said or 'your question'}. {DECIDED_EDIT}"
    columns = f"The dataset has {len(names)} columns{f': {shown}' if shown else ''}. "
    content = (
        (f"Your last answer was refused: {refusal}. " if refusal else "")
        + (f"{before} It is asked again so you can keep it or change it. " if before else "")
        + f"{columns}To state a claim, choose State a claim and {asked}"
    )
    return render(
        CHECKPOINTS[STATE_CLAIM.name], content, approve=_OPTIONS[0].label, language=language
    )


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
    # who proposed it stays with it, so a later run does not take it for the student's own words
    kept = {k: claim[k] for k in ("proposed_by", "question_by") if claim.get(k)}
    return json.dumps({**{k: claim[k] for k in parts}, **kept}, sort_keys=True, ensure_ascii=False)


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
    # an earlier answer code carries is code's write, noted as used; it is not an answer now
    ws.put(KEY, {"status": "stated", **claim}, Actor.code)
    earlier.note_carried(ctx, ws, earlier.CLAIM_TOPIC, found, claim_words(claim))
    return True


class ClaimDraft(BaseModel):
    """The claim the agent proposes from what the student said: the columns, the direction and the
    claim in one line of the student's words. Code checks every part."""

    exposure: str = Field(description="The column of the dictionary that is the exposure.")
    outcome: str = Field(description="The column of the dictionary that is the outcome.")
    direction: Literal["> 0", "< 0", "!= 0", "≈ 0"] = Field(
        description="What the student expects: > 0 higher exposure and higher outcome, < 0 higher "
        "exposure and lower outcome, != 0 a difference either way, ≈ 0 no difference."
    )
    says: str = Field(
        description="The hypothesis in one line, in the student's own words and language, as "
        "'<exposure in words> goes with <what the outcome does>'. No number of your own."
    )
    topic: str = Field(max_length=60, description="What the study is about, in a few words.")
    why: str = Field(max_length=140, description="Why it matters, one line in the student's words.")


_DRAFT = CallSpec(
    "draft_claim",
    (),
    "the claim is asked as before: the researcher types its parts",
    timeout_s=45,
)
_DRAFT_PROSE = """\
You read what a researcher said they want to study and the columns of their data, and \
propose the one hypothesis they most likely mean, in {name}, in their own words. Use only columns \
of the dictionary. Use the pair the researcher already confirmed at the data step, if provided. \
The researcher confirms or changes the claim next. Do not decide for them, and write no \
result or number of your own."""

#: The inputs of a run that hold the student's goal in their words.
_GOAL_KEYS = ("objective", "goal", "research_goal", "problem", "question")


def _goal(ctx: RunContext, decided: dict[str, str], said: str = "") -> str:
    """What the student said they want to study, in their words: what they just typed, else the
    question confirmed at the data step, else the goal of the run."""
    params = getattr(getattr(getattr(ctx, "request", None), "inputs", None), "params", None) or {}
    goal = next((str(params[k]) for k in _GOAL_KEYS if params.get(k)), "")
    return " ".join((said or decided.get("question") or goal).split())[:600]


def _checked(
    draft: ClaimDraft, dictionary: dict[str, dict[str, Any]], decided: dict[str, str], goal: str
) -> ClaimDraft | None:
    """The draft when code accepts it: columns of the dictionary (the confirmed pair wins), a line
    of words that holds no number the student's words and the column names lack, a topic and a
    reason. ``None`` otherwise, and the claim is asked as before."""
    exposure = decided.get("exposure") or draft.exposure
    outcome = decided.get("outcome") or draft.outcome
    if exposure not in dictionary or outcome not in dictionary or exposure == outcome:
        return None
    held = [goal, *dictionary]
    says, topic, why = (plain_words(x, held) for x in (draft.says, draft.topic, draft.why))
    if not (says and topic and why):
        return None
    return draft.model_copy(
        update={"exposure": exposure, "outcome": outcome, "says": says, "topic": topic, "why": why}
    )


def _draft_call(
    ctx: RunContext, dictionary: dict[str, dict[str, Any]], decided: dict[str, str], goal: str
) -> dict[str, Any]:
    """The arguments of the call that drafts the claim: the student's words, the pair they
    confirmed and the columns with their meanings."""
    pair = {k: v for k, v in decided.items() if k in ("exposure", "outcome")}
    task = {
        "student_said": goal,
        **({"confirmed_pair": pair} if pair else {}),
        "columns": {
            c: str(row.get("meaning") or "")[:80] for c, row in list(dictionary.items())[:80]
        },
    }
    return {
        "system": _DRAFT_PROSE.format(name=NAMES["vi" if ctx.language == "vi" else "en"]),
        "role": "stage",
        "task": json.dumps(task, ensure_ascii=False),
        "finish": Finish(ClaimDraft, lambda said, trace: []),
        "repairs": 1,
        "key": "draft-claim:" + hashlib.sha256(goal.encode()).hexdigest()[:12],
    }


def proposed_claim(
    ctx: RunContext, dictionary: dict[str, dict[str, Any]], decided: dict[str, str], said: str = ""
) -> ClaimDraft | None:
    """The claim the agent proposes for the student to confirm, or ``None`` when no model answers
    or no answer passes the checks of code. Runs in a worker thread, as the question does."""
    goal = _goal(ctx, decided, said)
    if not goal or ctx.mode == InteractionMode.auto:  # an auto run states no claim
        return None
    result = call_blocking(ctx, _DRAFT, **_draft_call(ctx, dictionary, decided, goal))
    found = None if result is None else result.output
    return None if found is None else _checked(found, dictionary, decided, goal)


async def proposed_claim_async(
    ctx: RunContext, dictionary: dict[str, dict[str, Any]], decided: dict[str, str], said: str = ""
) -> ClaimDraft | None:
    """``proposed_claim`` for async code."""
    goal = _goal(ctx, decided, said)
    if not goal or ctx.mode == InteractionMode.auto:
        return None
    result = await call(ctx, _DRAFT, **_draft_call(ctx, dictionary, decided, goal))
    found = None if result is None else result.output
    return None if found is None else _checked(found, dictionary, decided, goal)


def _other_directions(direction: str) -> list[str]:
    """The directions beside the proposed one: the opposite first, then a difference either way."""
    flip = {"> 0": "< 0", "< 0": "> 0"}.get(direction)
    return [d for d in dict.fromkeys([flip, "!= 0", *_DIRECTION_ORDER]) if d and d != direction][:2]


def proposal_ask(draft: ClaimDraft) -> tuple[str, list[AskOption]]:
    """The question that proposes the claim in the student's words, and its options: yes, then the
    other directions. A typed answer is another hypothesis of the student's own."""
    flip = {"> 0": "< 0", "< 0": "> 0"}.get(draft.direction)
    others = [
        (
            d,
            _DIRECTION_LABELS[d],
            # the opposite only of a proposal with a direction; beside "goes with", one direction
            f"Tests the opposite: {DIRECTION_WORDS[d]}."
            if d == flip
            else f"Tests one direction: {DIRECTION_WORDS[d]}."
            if d in ("> 0", "< 0")
            else f"Tests {DIRECTION_WORDS[d]}.",
        )
        for d in _other_directions(draft.direction)
    ]
    asked = f"{PROPOSED_HEAD} {draft.says}\n{PROPOSED_TAIL}"
    return asked, options_of(_YES_LABEL, _YES_DOES, others)


def _proposed_take(
    ctx: RunContext,
    ws: Workspace,
    answer: Any,
    dictionary: dict[str, dict[str, Any]],
    decided: dict[str, str],
    draft: ClaimDraft,
    typed: bool = False,
) -> str | None:
    """Store the claim the student confirmed, with the direction they chose; the reason when it is
    refused. Typed words are not handled here: the caller drafts again from them, and ``typed``
    says the draft is of their own words."""
    direction = draft.direction
    if (key := chosen_key(answer.option_id)) is not None:
        if key not in DIRECTION_WORDS:
            return f"{key!r} is not a direction"
        direction = key
    claim = {
        "topic": draft.topic,
        "question": decided.get("question") or draft.says,
        "why": draft.why,
        "outcome": draft.outcome,
        "exposure": draft.exposure,
        "direction": direction,
    }
    prefilled = {p for p in RECORDED_PARTS if p in decided and decided[p] == claim[p]}
    if (refusal := claim_refusal(claim, dictionary)) is None:
        # the review proposed it and the student approved it: the idea is not their own words
        proposed = (
            {}
            if typed
            else {
                "proposed_by": "agent",
                "question_by": "researcher" if decided.get("question") else "agent",
            }
        )
        with under_answer(answer.ref("student_claim")):
            ws.put(KEY, {"status": "stated", **claim, **proposed}, Actor.user, answer=answer)
            record_parts(ws, claim, prefilled)
        earlier.keep(ctx, ws, earlier.CLAIM_TOPIC, claim_word({**claim, **proposed}))
    return refusal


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
        with under_answer(answer.ref("student_claim")):
            ws.put(KEY, {"status": "stated", **claim}, Actor.user, answer=answer)
            record_parts(ws, claim, prefilled)
        earlier.keep(ctx, ws, earlier.CLAIM_TOPIC, claim_word(claim))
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
            "Does the researcher state a claim before the review?",
            [o.label for o in _OPTIONS],
            _OPTIONS[1].label,
            "the researcher is away",
        )
        ws.put(KEY, {"status": "skipped", "reason": "the researcher is away"}, Actor.code)
        return
    refusal = ""
    typed = False
    decided = decided_of(snapshot, dictionary)
    draft = proposed_claim(ctx, dictionary, decided)
    for _ in range(MAX_REFUSALS + 1):
        if draft is not None:
            asked, options = proposal_ask(draft)
            answer = ctx.ask(
                asked,
                options,
                options[0].id,
                _PROPOSED_WHY,
                counted=False,
                yours=True,
                header=PROPOSED_HEADER,
                action=STATE_CLAIM.name,
            )
            if answer.by != "researcher":  # an auto run states no claim
                ws.put(KEY, {"status": "skipped", "reason": "no claim stated"}, Actor.code)
                return
            if answer.option_id == OTHER_OPTION.id:
                # their own hypothesis, typed: it is proposed again from their words
                draft, typed = proposed_claim(ctx, dictionary, {}, answer.text), True
                continue
            if (
                refusal := _proposed_take(ctx, ws, answer, dictionary, decided, draft, typed)
            ) is None:
                return
            continue
        asked = question(dictionary, refusal, decided=decided, language=ctx.language)
        answer = ctx.ask(
            asked, _OPTIONS, SKIP, _WHY, counted=False, yours=True, action=STATE_CLAIM.name
        )
        if (refusal := _take(ctx, ws, answer, dictionary, decided)) is None:
            return
    ws.put(KEY, {"status": "refused", "reason": refusal}, Actor.code)


async def ask_claim_again(ctx: RunContext, ws: Workspace, before: str) -> None:
    """Put the question again because the researcher said to change the earlier answer, shown as
    ``before``."""
    snapshot = ws.get("snapshot")
    dictionary = dictionary_rows(snapshot) if snapshot is not None else {}
    refusal = ""
    typed = False
    decided = decided_of(snapshot, dictionary)
    draft = await proposed_claim_async(ctx, dictionary, decided)
    for _ in range(MAX_REFUSALS + 1):
        if draft is not None:
            asked, options = proposal_ask(draft)
            answer = await ctx.ask_async(
                f"{before}\n{asked}" if before else asked,
                options,
                options[0].id,
                _PROPOSED_WHY,
                counted=False,
                yours=True,
                header=PROPOSED_HEADER,
                action=STATE_CLAIM.name,
            )
            if answer.by != "researcher":
                ws.put(KEY, {"status": "skipped", "reason": "no claim stated"}, Actor.code)
                return
            if answer.option_id == OTHER_OPTION.id:
                draft, typed = await proposed_claim_async(ctx, dictionary, {}, answer.text), True
                continue
            if (
                refusal := _proposed_take(ctx, ws, answer, dictionary, decided, draft, typed)
            ) is None:
                return
            continue
        asked = question(dictionary, refusal, before, decided, ctx.language)
        answer = await ctx.ask_async(
            asked, _OPTIONS, SKIP, _WHY, counted=False, yours=True, action=STATE_CLAIM.name
        )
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


#: The label of the first step of the trail of a researcher's hypothesis: the decision is the
#: source, and no card is cited until the agent attaches one in its role.
DECISION = "the researcher's decision"


def student_hypothesis(ws: Workspace, claim: dict[str, Any]) -> dict[str, Any]:
    """The first hypothesis from the student's claim. Code writes every field. Its only source is
    the decision of the researcher, with the direction they chose: it cites no card, because the
    cards of its map cell may point either way, and ``attach_evidence`` is how the agent adds each
    one in its role. It names no confounder, since nothing in the literature backs the claim
    itself yet."""
    exposure, outcome, direction = claim["exposure"], claim["outcome"], claim["direction"]
    claim_type = claim.get("claim_type") or "association"
    raw = ws.get("protocol")
    protocol = Protocol.model_validate(raw) if raw else None
    exposure_key, outcome_key = _cell_keys(ws, protocol, exposure, outcome) or (exposure, outcome)
    proposed = claim.get("proposed_by") == "agent"
    who = "Stated by the student"
    if proposed:
        who = "Proposed by the review and approved by the student"
    stored: dict[str, Any] = {
        "id": f"H{len(_hypotheses(ws)) + 1}",
        "origin": PROPOSED if proposed else STUDENT,
        **(
            {"approved_by": "researcher", "question_by": claim.get("question_by")}
            if proposed
            else {}
        ),
        "statement": (
            f"{who}: exposure {exposure}, outcome {outcome}; expects {DIRECTION_WORDS[direction]}."
        ),
        "claim_type": claim_type,
        "exposure": exposure_key,
        "outcome": outcome_key,
        "card_ids": [],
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
                "card_ids": [],
                "label": DECISION,
                "source": "proposed by the review, approved by the researcher"
                if proposed
                else "stated by the researcher",
                "direction": direction,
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


STATEMENT_TOOL = "write_student_statement"


class StatementArgs(BaseModel):
    hypothesis_id: str = Field(
        description="The id of the hypothesis that holds the student's claim."
    )
    statement: str = Field(
        min_length=20,
        description="The claim as a scientific statement, in the language of the run: the "
        "population, the contrast and the outcome in the meaning of the columns. It names the "
        "exposure and the outcome column of the claim. It states the direction the student gave "
        "and no other, and adds none the student did not give.",
    )
    direction: Literal["> 0", "< 0", "!= 0", "≈ 0"] = Field(
        description="The direction your statement expresses; it must be the student's own."
    )


def _spelled(text: str) -> str:
    return " ".join(text.lower().replace("_", " ").split())


def _statement(ctx: RunContext, args: StatementArgs) -> dict[str, Any]:
    """Replace the template statement of the student's claim by the agent's, after code checks
    that it names the columns of the claim and states the student's direction. The student's words
    stay in ``draft_estimand.student_quote``; claim key, columns and direction never change."""
    ws = current_workspace()
    if not (ws.get("limits") or {}).get("outcome_tasks"):
        return {"error": "the statement of the student's claim is written by code in this run"}
    found = [h for h in _hypotheses(ws) if h["id"] == args.hypothesis_id]
    if not found or not researcher_claim(found[0]):
        return {"error": f"{args.hypothesis_id} is not the student's claim"}
    h = found[0]
    if args.direction != h["prediction"]:
        return {
            "error": f"the student's direction is {h['prediction']}, not {args.direction}; "
            "the statement states theirs and no other"
        }
    text = _spelled(args.statement)
    columns = (*h["variables"]["exposure"], *h["variables"]["outcome"])
    if missing := [c for c in columns if _spelled(c) not in text]:
        return {
            "error": f"the statement does not name the column {', '.join(missing)} of the claim; "
            "name each column (its label may stand beside it)"
        }
    written = {**h, "statement": args.statement.strip(), "statement_by": "agent"}
    with ws.exclusive():
        ws.put(
            "hypotheses",
            [written if x["id"] == h["id"] else x for x in _hypotheses(ws)],
            Actor.code,
        )
    return {"id": h["id"], "statement": written["statement"]}


ATTACH_TOOL = "attach_evidence"


class CardRole(BaseModel):
    card_id: str
    role: Literal["support", "contrast", "mechanism"] = Field(
        description="support: the card's result points the way the claim says. contrast: it "
        "points the other way, shows no change or differs in design or population, and the "
        "claim has to answer it. mechanism: it explains how the exposure could act, whatever "
        "its direction."
    )
    reason: str = Field(
        min_length=10,
        description="One sentence on why the card has this role for this claim, naming what in "
        "its design, measure or population drives it.",
    )


class AttachArgs(BaseModel):
    hypothesis_id: str = Field(
        description="The id of the hypothesis that holds the student's claim."
    )
    cards: list[CardRole] = Field(min_length=1)


def _card_facts(
    ws: Workspace, h: dict[str, Any], card: Card, planned: tuple[str, ...] | None
) -> dict[str, Any]:
    """What code reads from a stored card and its appraisal for the claim's pair: the design, the
    measure and the direction of the effects, read on the good side of the outcome."""
    pair = [e for e in card.effects if (e.exposure, e.outcome) == (h["exposure"], h["outcome"])]
    columns = h["variables"]["exposure"]
    own: list[Effect] = [e for e in pair if e.exposure_column in columns] or pair
    appraisal = next(
        (
            Appraisal.model_validate(a)
            for a in ws.get("appraisals") or []
            if a["card_id"] == card.card_id
        ),
        None,
    )
    direction = _card_direction(own)
    return {
        "design": appraisal.design.value if appraisal else (card.design.value or None),
        "measure": ", ".join(dict.fromkeys(e.measure for e in own)) or None,
        "direction": direction,
        "points_the_claims_way": None
        if planned is None or direction not in ("positive", "negative", "null")
        else direction in planned,
    }


def _attach(ctx: RunContext, args: AttachArgs) -> dict[str, Any]:
    """Add stored evidence cards to the researcher's hypothesis, each in its role. Code
    reads the design, the measure and the direction from the card; the agent gives the role and
    the reason. The researcher's direction and words stay as they are."""
    ws = current_workspace()
    found = [h for h in _hypotheses(ws) if h["id"] == args.hypothesis_id]
    if not found or not researcher_claim(found[0]):
        return {"error": f"{args.hypothesis_id} is not the researcher's claim"}
    h = found[0]
    stored = {c["card_id"]: Card.model_validate(c) for c in ws.get("cards") or []}
    if gone := [c.card_id for c in args.cards if c.card_id not in stored]:
        return {"error": f"these cards are not stored: {gone}"}
    planned = _planned_on_good_side(h["prediction"], falling_is_good(ws, h))
    steps: list[dict[str, Any]] = []
    for given in dict.fromkeys(c.card_id for c in args.cards):
        role = next(c for c in args.cards if c.card_id == given)
        facts = _card_facts(ws, h, stored[given], planned)
        if role.role == "support" and facts["points_the_claims_way"] is False:
            return {
                "error": f"{given} reads {facts['direction']} and the claim expects "
                f"{h['prediction']}, so it is not support: attach it as contrast"
            }
        steps.append({"card_id": given, "role": role.role, "reason": role.reason.strip(), **facts})
    ids = list(dict.fromkeys([*h["card_ids"], *(s["card_id"] for s in steps)]))
    written = {
        **h,
        "card_ids": ids,
        "evidence_trail": [
            *h["evidence_trail"],
            {
                "cell": {"exposure": h["exposure"], "outcome": h["outcome"]},
                "card_ids": [s["card_id"] for s in steps],
                "label": "evidence attached by the agent, each card in its role",
                "cards": steps,
            },
        ],
    }
    with ws.exclusive():
        ws.put(
            "hypotheses",
            [written if x["id"] == h["id"] else x for x in _hypotheses(ws)],
            Actor.code,
        )
    return {"id": h["id"], "attached": steps}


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
        ),
        HarnessTool(
            Tool(
                STATEMENT_TOOL,
                "Write the student's claim as a scientific statement in place of the line code "
                "wrote. Code keeps the columns, the direction and the student's words, and "
                "refuses a statement that misses a column or states another direction.",
                StatementArgs,
                _statement,
                mutates=True,
            ),
            RECORD_CLAIM.name,
        ),
        HarnessTool(
            Tool(
                ATTACH_TOOL,
                "Attach cards of the map cell to the researcher's hypothesis, each in its role: "
                "support, contrast or mechanism, with a reason. Code reads the design, the "
                "measure and the direction from the card. A card whose direction is opposite to "
                "the claim's is attached as contrast, never as support. The researcher's "
                "direction and words do not change; the cards inform the claim, they do not "
                "overrule it.",
                AttachArgs,
                _attach,
                mutates=True,
            ),
            ATTACH_EVIDENCE.name,
        ),
    ]
