"""What the student brings decides how the stage starts.

A claim (``intent.kind`` test) is drafted by code as the first hypothesis, in the student's own
words, and the review searches for its pair only (a brief). References with a DOI are looked up and
become the first records of the first search round. For a run with a dataset and no stated
question the agent reads the exploration notes the researcher asked of the exploration rows
(``Inputs.exploration_notes``). Whatever the stage does not do is a stated limit, never a silence.

Code reads the case here once, in the prelude, and keeps what the steps after it need in the
objects ``entry`` and ``exploration_notes``."""

from __future__ import annotations

from typing import Any, Literal

from logos_contract import IntentKind, ResearchCase
from logos_contract.artifacts.evidence import claim_key, pair_key
from logos_contract.words import DIRECTION_WORDS
from logos_engine import Tool
from logos_engine.context import RunContext
from logos_engine.harness import Actor, HarnessTool, Workspace, current_workspace
from pydantic import BaseModel, Field

from logos_hypothesis import ledger
from logos_hypothesis.evidence.search import LOOKUP
from logos_hypothesis.falsification import falsification, sesoi_suggestion
from logos_hypothesis.hypotheses import STUDENT, _hypotheses, known_gaps, student_ids
from logos_hypothesis.snapshot_view import dictionary as dictionary_rows
from logos_hypothesis.student_claim import KEY as CLAIM_KEY
from logos_hypothesis.student_claim import RECORD_CLAIM, student_hypothesis

#: The workspace object of the case parts the steps read.
ENTRY = "entry"
#: The workspace object of the exploration notes of the run.
NOTES = "exploration_notes"
RECORD_TOOL = "record_case_claim"
MAP_TOOL = "map_claim_columns"
#: The note of a hypothesis from a note of the exploration rows.
NOTES_WORDS = (
    "Each note answers a question the researcher asked of the exploration rows only. Its numbers "
    "are exploratory: a hypothesis built from a note stays exploratory until the researcher locks "
    "it and the confirmation rows are computed twice."
)
#: Why a claim is checked in a brief only.
BRIEF_LIMIT = (
    "literature: the review looked for the pair of the stated claim only (a brief), not for the "
    "whole field, so the stage makes no claim of novelty"
)


def prelude_entry(ctx: RunContext, ws: Workspace) -> None:
    """Keep the parts of the case that set the start, choose the depth of the review, and keep the
    notes. It runs after the question and limits are stored."""
    try:
        case = ResearchCase.from_params(ctx.params)
    except ValueError:
        return  # ``read_job`` has refused the case already
    kind = case.intent.kind
    literature = [r for r in case.references if r.role == "literature"]
    ws.put(
        ENTRY,
        {
            "kind": kind.value,
            "problem": case.problem.text if case.problem else "",
            "problem_by": case.problem.source if case.problem else "",
            "problem_original": case.problem.original_text if case.problem else None,
            "intent": case.intent.text.strip(),
            "dois": list(dict.fromkeys(d for r in literature if (d := r.doi) is not None)),
            "citations": [r.citation for r in literature if r.doi is None],
        },
        Actor.code,
    )
    limits = dict(ws.get("limits") or {})
    if _stated_claim(ws) and limits.get("review_depth") != "brief":
        # a claim needs the field's answer on its pair, not a review of the whole field
        brief_limits = {
            "review_depth": "brief",
            "max_search_rounds": ctx.settings.brief_search_rounds,
        }
        ws.put("limits", {**limits, **brief_limits}, Actor.code)
    notes = [n.model_dump(mode="json") for n in ctx.request.inputs.exploration_notes]
    if notes:
        ws.put(NOTES, {"notes": notes}, Actor.code)


def notes_view(ws: Workspace, value: Any) -> Any:
    """The notes as the agent reads them, with what they are worth."""
    return {**value, "what_a_note_is_worth": NOTES_WORDS} if value else value


# -- the claim of the student as the first hypothesis ----------------------------------------------


class _NoArgs(BaseModel):
    pass


class MapColumnsArgs(BaseModel):
    exposure: str = Field(description="The dataset column the claim says is the exposure.")
    outcome: str = Field(description="The dataset column the claim says is the outcome.")
    direction: str = Field(
        description=f"One of {', '.join(DIRECTION_WORDS)}. Carry the direction in the student's "
        "question through to this contrast. With the named reference, higher means > 0 and lower "
        "means < 0. Use != 0 for a question about a difference or association with no direction. "
        "Report doubts about a directional claim separately from mapping its direction."
    )
    direction_reason: str = Field(
        default="",
        description="Quote the words that set the direction and identify the reference group or "
        "level. If the question leaves the direction open, say so.",
    )
    claim_type: Literal["association", "causal"] = Field(
        default="association",
        description="causal when the student's words ask whether the exposure changes the "
        "outcome; association when they ask whether the two go together. A describe or compare "
        "question takes association.",
    )
    question_kind: Literal["describe", "compare", "associate", "effect"] | None = Field(
        default=None,
        description="What the student's question asks, read from their words: describe, compare, "
        "associate or effect.",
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


def case_claim_call(ws: Workspace) -> tuple[str, BaseModel] | None:
    """The call that drafts the student's claim of the case as the first hypothesis: when the
    intent is test, the student stated none in the question, and none is stored yet. It needs no
    review, so it comes first."""
    if not _stated_claim(ws):
        return None
    if (ws.get(CLAIM_KEY) or {}).get("status") == "stated" or student_ids(ws):
        return None
    return (RECORD_TOOL, _NoArgs())


def _stated_claim(ws: Workspace) -> bool:
    """A test can check a claim the person stated. A goal still needs a hypothesis of the agent."""
    entry = ws.get(ENTRY) or {}
    if (
        entry.get("kind") != IntentKind.test.value
        or not entry.get("problem")
        or entry.get("problem_by", "researcher") != "researcher"
    ):
        return False
    reading = (ws.get("snapshot") or {}).get("question_reading")
    return reading is None or reading.get("input_kind") in ("question", "claim")


def case_hypothesis(ws: Workspace, entry: dict[str, Any]) -> dict[str, Any]:
    """The student's claim, in their words, before any column is named. Code writes every field;
    the columns are mapped later (``map_claim_columns``) and until then the known gaps say so."""
    stored: dict[str, Any] = {
        "id": f"H{len(_hypotheses(ws)) + 1}",
        "origin": STUDENT,
        "statement": entry["problem"],
        "claim_type": "association",
        "exposure": "",
        "outcome": "",
        "card_ids": [],
        "variables": {"exposure": [], "outcome": [], "covariates": []},
        "draft_estimand": {
            "population": "",
            "exposure_contrast": "set when the columns are named",
            "outcome": "",
            "summary_measure": "set in the design stage",
            # what the student wrote, kept as typed: the design stage reads the question from it
            "student_quote": str(entry["problem"]),
        },
        "prediction": "!= 0",
        "falsify": falsification("!= 0", [], []),
        "confounders": [],
        "constructs": [],
        "contribution_type": "user_defined",
        "claim_key": claim_key([], [], "!= 0"),
        "pair_key": pair_key([], []),
        "prior_effect_range": None,
        "sesoi_suggestion": sesoi_suggestion(None),
        "evidence_trail": [],
        "prior_art": None,
        "basis": "question",
        "student_words": {"claim": entry["problem"], "intent": entry["intent"]},
    }
    return stored


def _record(ctx: RunContext, args: _NoArgs) -> dict[str, Any]:
    ws = current_workspace()
    entry = ws.get(ENTRY)
    if not _stated_claim(ws):
        return {"error": "there is no stated claim to record as the researcher's"}
    if not entry or student_ids(ws):
        return {"error": "the claim of the case is stored already"}
    stored = case_hypothesis(ws, entry)
    with ws.exclusive():
        ws.put("hypotheses", [*_hypotheses(ws), stored], Actor.code)
    known_gaps(ws)
    return {"id": stored["id"]}


def _map(ctx: RunContext, args: MapColumnsArgs) -> dict[str, Any]:
    """Name the dataset columns of the student's claim. The words stay the student's."""
    ws = current_workspace()
    found = _hypotheses(ws)
    first = next(
        (h for h in found if h.get("student_words") and not h["variables"]["exposure"]), None
    )
    snapshot = ws.get("snapshot")
    if first is None:
        return {"error": "the claim of the student names its columns already, or there is none"}
    if snapshot is None or ws.get("evidence_map") is None:
        return {"error": "name the columns once the dataset and the evidence map exist"}
    dictionary = dictionary_rows(snapshot)
    for part, column in (("exposure", args.exposure), ("outcome", args.outcome)):
        if column not in dictionary:
            return {"error": f"the {part} {column!r} is not a column of the dataset dictionary"}
    if args.direction not in DIRECTION_WORDS:
        return {"error": f"the direction must be one of {', '.join(DIRECTION_WORDS)}"}
    if refusal := ledger.reading_refusal(
        ws, args.question_kind, args.claim_type, args.assignment_refs
    ):
        return {"error": refusal}
    claim = {
        "exposure": args.exposure,
        "outcome": args.outcome,
        "direction": args.direction,
        "claim_type": args.claim_type,
        # the student's words, which the design stage reads the question from
        "question": first["student_words"]["claim"],
    }
    mapped = {
        **student_hypothesis(ws, claim),
        "id": first["id"],
        "statement": first["statement"],
        "basis": first["basis"],
        "student_words": first["student_words"],
        "direction_reason": args.direction_reason.strip(),
    }
    # what the question asks and how its exposure was assigned is the agent's reading, not the
    # student's word: it is recorded apart, by the agent
    reading = (
        {
            "question_kind": args.question_kind,
            "kind_reason": args.kind_reason.strip(),
            "assignment_refs": list(args.assignment_refs),
            "assignment_quote": args.assignment_quote.strip(),
        }
        if args.question_kind
        else {}
    )
    ws.put(
        "hypotheses",
        [{**mapped, **reading} if h["id"] == first["id"] else h for h in found],
        Actor.code,
    )
    # The words are the researcher's. The contrast, its direction and its kind are the agent's
    # reading of those words.
    ledger.record_hypothesis(ws, {**mapped, **reading}, "agent")
    known_gaps(ws)
    return {"id": mapped["id"], "claim_key": mapped["claim_key"]}


def tools() -> list[HarnessTool]:
    return [
        HarnessTool(
            Tool(
                RECORD_TOOL,
                "Store the claim the student brought as the first hypothesis, in their words. "
                "Code calls it; you do not.",
                _NoArgs,
                _record,
                mutates=True,
            ),
            RECORD_CLAIM.name,
        ),
        HarnessTool(
            Tool(
                MAP_TOOL,
                "Name the dataset columns and the direction of the student's claim (the "
                "hypothesis that holds the student's words and no columns yet). Call it once "
                "the evidence map exists. The statement stays the student's words.",
                MapColumnsArgs,
                _map,
                mutates=True,
            ),
            RECORD_CLAIM.name,
        ),
    ]


# -- what the stage did not do ------------------------------------------------------------------


def gaps(ws: Workspace) -> list[str]:
    """The limits of the start: a claim reviewed as a brief, and a reference that was not found."""
    found: list[str] = []
    if _stated_claim(ws) and (ws.get("limits") or {}).get("review_depth") == "brief":
        found.append(BRIEF_LIMIT)
    for doi in (ws.get(LOOKUP) or {}).get("missing") or []:
        found.append(f"reference {doi} could not be looked up, so the review did not start from it")
    return found
