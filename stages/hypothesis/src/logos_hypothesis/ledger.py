"""The decisions of the hypothesis stage, recorded when each one is made, on top of the snapshot's.

- A proposed hypothesis: the predicted direction with the reason the agent gave; the mechanism of
  a theory hypothesis; the margin its cited cards suggest (code's). Each third column the agent
  argues for the pair is its proposal of the column's role, derived by code from the parts the
  agent states (``logos_contract.handoff_decisions.role_of``), with the parts in words as its
  reason and the cards and sources it cites. It stays a proposal and places nothing on the timeline.
- An independent reading of the same parts (``roles``) may contest the proposal; a column only the
  rivals named takes that reading as a one-shot proposal.
- The gaps the review works on, the researcher's or code's.

A researcher's hypothesis records the researcher's decisions, confirmed. The hand-off fills the
confounders, the prediction and the mechanism of each hypothesis from the records in force."""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any

from logos_contract.handoff_dataset import Timeline
from logos_contract.handoff_decisions import (
    ASSIGNMENT,
    COLUMN_TIME,
    COVARIATE_ROLE,
    DIRECTION,
    EXPLORATION_SEEN,
    GAP,
    MARGIN,
    MECHANISM,
    QUESTION_KIND,
    ROLE_PARTS,
    Decision,
    RoleParts,
    parts_words,
    role_of,
    role_subject,
)
from logos_engine import decisions, statements
from logos_engine.decisions import COLUMN_KINDS
from logos_engine.harness import Workspace
from logos_engine.i18n import add_words
from logos_engine.quotes import normalise_quote

from logos_hypothesis import study_intent

STAGE = "hypothesis"


def upstream(ws: Workspace) -> list[dict[str, Any]]:
    """The records of the snapshot the stage reads."""
    return list((ws.get("snapshot") or {}).get("decisions") or [])


def held(ws: Workspace) -> list[Decision]:
    """Every record so far: the snapshot's, with their present status, then this stage's."""
    return decisions.of_workspace(ws, upstream(ws))


def note(ws: Workspace, **fields: Any) -> str | None:
    """Write one record; why it was refused, or None when it was written or added nothing. A
    researcher's record no answer of theirs allows is written as the agent's, and the stage
    review lists why."""
    try:
        made = decisions.note(
            ws, upstream(ws), stage=STAGE, **decisions.citing_the_running_answer(ws, fields)
        )
    except decisions.DecisionRefused as refused:
        return str(refused)
    if fields.get("by") == "researcher" and made.by != "researcher":
        ws.note_decided(
            f"Not recorded as the researcher's: {made.kind} of {made.subject}: {made.reason}"
        )
    return None


def statement_frame(ws: Workspace) -> statements.Frame:
    """What the researcher's own words may settle at a question of this stage: the order of a
    column, the role of a third column for a hypothesis's pair, a cause of both that no column
    measures and a margin, on the columns of the snapshot and the hypotheses so far. Before there
    is a hypothesis there is no pair to speak of, and the words are read only for what the
    researcher says they have already seen."""
    hypotheses = [h for h in ws.get("hypotheses") or [] if h.get("variables")]
    if not hypotheses:
        return statements.declarations_frame(STAGE, upstream)
    rows = (ws.get("snapshot") or {}).get("dictionary") or []
    pairs = list(
        dict.fromkeys(
            (e, o)
            for h in hypotheses
            for e in h["variables"]["exposure"]
            for o in h["variables"]["outcome"]
        )
    )
    return statements.Frame(
        stage=STAGE,
        columns={str(r["column"]): str(r.get("meaning") or "") for r in rows if "column" in r},
        pairs=pairs,
        hypotheses={
            h["id"]: (h["variables"]["exposure"][0], h["variables"]["outcome"][0])
            for h in hypotheses
            if len(h["variables"]["exposure"]) == len(h["variables"]["outcome"]) == 1
        },
        upstream=upstream,
        took=study_intent.took,
    )


#: What a column the researcher placed after the exposure is, in words.
MEDIATOR_NOT_ADJUSTED = "possible mediator, not adjusted"

_MEDIATOR = ("Mediator: you placed ", " after ", ", so it is read as a possible mediator, not ")
_MEDIATOR_TAIL = (
    "adjusted for, and never as a cause of both ",
    " and ",
    ". To change it, say so in your note at this review.",
)
#: The line of what the stage decided for a column the researcher placed after the exposure.
MEDIATOR_LINE = (
    f"{_MEDIATOR[0]}{{column}}{_MEDIATOR[1]}{{exposure}}{_MEDIATOR[2]}{_MEDIATOR_TAIL[0]}"
    f"{{exposure}}{_MEDIATOR_TAIL[1]}{{outcome}}{_MEDIATOR_TAIL[2]}"
)

add_words(
    "vi",
    anchored=[
        (
            re.compile(
                rf"^((?:- )?){re.escape(_MEDIATOR[0])}(\S+){re.escape(_MEDIATOR[1])}(\S+)"
                rf"{re.escape(_MEDIATOR[2] + _MEDIATOR_TAIL[0])}(\S+){re.escape(_MEDIATOR_TAIL[1])}"
                rf"(\S+){re.escape(_MEDIATOR_TAIL[2])}$",
                re.M,
            ),
            lambda m: (
                f"{m[1]}Biến trung gian: bạn xếp {m[2]} sau {m[3]}, nên {m[2]} được coi là biến "
                f"trung gian có thể có, không được điều chỉnh, và không bao giờ là nguyên nhân "
                f"chung của {m[4]} và {m[5]}. Muốn đổi, hãy nói trong ghi chú ở bước duyệt này."
            ),
        )
    ],
)


def after_exposure(ws: Workspace) -> dict[str, Decision]:
    """The columns the researcher said were recorded after the exposure, each with their record:
    their own confirmed order, read by code from their words (``typed_words.TIMES``)."""
    rows = (ws.get("snapshot") or {}).get("dictionary") or []
    records = held(ws)
    found = {}
    for column in dict.fromkeys(str(r["column"]) for r in rows if "column" in r):
        said = decisions.researcher_answer(records, COLUMN_TIME, column)
        if said is not None and said.value == "after":
            found[column] = said
    return found


def record_after_roles(ws: Workspace) -> list[str]:
    """Give each column the researcher placed after the exposure the role "possible mediator, not
    adjusted" for each pair of the hypotheses, derived by code from their order; the refusals. The
    agent cannot name such a column a confounder (``parts_problems``)."""
    placed = after_exposure(ws)
    refused: list[str] = []
    for h in ws.get("hypotheses") or []:
        for exposure, outcome in pairs(h):
            for column, said in placed.items():
                if column in (exposure, outcome):
                    continue
                found = note(
                    ws,
                    kind=COVARIATE_ROLE,
                    subject=role_subject(exposure, outcome, column),
                    value="mediator",
                    by="code",
                    derived=True,
                    rests_on=[said.id],
                    reason=f"{MEDIATOR_NOT_ADJUSTED}: you placed {column} after {exposure}",
                    evidence_refs=list(said.evidence_refs),
                )
                if found:
                    refused.append(found)
                else:
                    ws.note_decided(
                        MEDIATOR_LINE.format(column=column, exposure=exposure, outcome=outcome)
                    )
    return refused


def readable_refs(ws: Workspace) -> set[str]:
    """The sources a part of a role may cite: a stored card, or a passage a record of the
    snapshot rests on."""
    cards = {f"card:{c['card_id']}" for c in ws.get("cards") or []}
    return cards | {ref for r in held(ws) for ref in r.evidence_refs if ref.startswith("passage:")}


def source_problems(ws: Workspace, parts: RoleParts, columns: Sequence[str] = ()) -> list[str]:
    """The parts known from a source the stage does not hold, or from a passage bound to none of
    ``columns`` (the third column and the pair it speaks of; ``decisions.bound``)."""
    return decisions.part_source_problems(
        parts, readable_refs(ws), held(ws), [c for c in columns if c]
    )


def role_fields(parts: RoleParts, cards: Sequence[str] = ()) -> dict[str, Any]:
    """The fields of a ``covariate_role`` record derived from its parts: the role, the parts in
    words as its reason, and the cards and sources it rests on."""
    sources = [getattr(parts, k).source for k in ROLE_PARTS if getattr(parts, k).source]
    return {
        "value": role_of(parts),
        "reason": parts_words(parts),
        "evidence_refs": list(dict.fromkeys([*cards, *sources])),
        "parts": parts,
    }


def pairs(h: dict[str, Any]) -> list[tuple[str, str]]:
    """The column pairs of ``h``; its concepts when it names no column."""
    variables = h.get("variables") or {}
    found = [
        (e, o) for e in variables.get("exposure") or [] for o in variables.get("outcome") or []
    ]
    return found or [(h["exposure"], h["outcome"])]


def _premises(ws: Workspace, h: dict[str, Any], by: str) -> list[str]:
    """Record each third column the hypothesis argues and the role its parts give; the refusals.
    An agent's role of a column is derived from its parts; a confounder only cards name, and the
    researcher's, are common causes on the cards or the researcher's word. A column code took from
    the rivals carries no parts: its role is the independent reading's (``roles``)."""
    refused: list[str] = []
    for entry in h.get("confounders") or []:
        cards = [f"card:{c}" for c in entry.get("card_ids") or []]
        if entry.get("parts"):
            fields = role_fields(RoleParts.model_validate(entry["parts"]), cards)
        elif by == "researcher" or not entry.get("column"):
            fields = {"value": "common_cause", "evidence_refs": cards}
        else:
            continue
        for exposure, outcome in pairs(h):
            found = note(
                ws,
                kind=COVARIATE_ROLE,
                subject=role_subject(exposure, outcome, entry.get("column") or entry["name"]),
                by=by,
                **fields,
            )
            refused += [found] if found else []
    return refused


#: The shortest quote (in characters, once folded) that can stand for a passage.
MIN_ASSIGNMENT_QUOTE = 20


def passages_of(ws: Workspace, columns: Sequence[str]) -> dict[str, list[str]]:
    """The text of each passage (``passage:...``) the dataset stage found about ``columns``, by
    ref: what its records of those columns say and the quote of their timeline claim."""
    snapshot = ws.get("snapshot") or {}
    found: dict[str, list[str]] = {}
    for r in upstream(ws):
        if r.get("kind") in COLUMN_KINDS and r.get("subject") in columns:
            for ref in r.get("evidence_refs") or []:
                if str(ref).startswith("passage:") and r.get("reason"):
                    found.setdefault(str(ref), []).append(str(r["reason"]))
    timeline = Timeline.of_snapshot(snapshot)
    for column in columns:
        claim = timeline.columns.get(column)
        if claim is not None and claim.evidence is not None:
            ref = f"passage:{claim.source}:{claim.evidence.locator}"
            found.setdefault(ref, []).append(claim.evidence.quote)
    return found


def assignment_verified(ws: Workspace, h: dict[str, Any], quote: str, refs: Sequence[str]) -> bool:
    """Whether ``quote`` is words of a cited passage the dataset stage found about an exposure
    column of ``h``, compared as text with the passages the snapshot holds; the agent's word that
    a passage says it is no ground. A passage about no exposure column, a ref the snapshot does not
    hold and a quote too short to stand for a passage verify nothing."""
    words = normalise_quote(quote)
    if len(words) < MIN_ASSIGNMENT_QUOTE:
        return False
    held_passages = passages_of(ws, list((h.get("variables") or {}).get("exposure") or []))
    return any(
        _affirmed(words, normalise_quote(text))
        for ref in refs
        for text in held_passages.get(ref, [])
    )


#: Words that turn a sentence about an assignment into its denial ("not randomly assigned").
_DENIAL = re.compile(r"\b(not|no|never|non|without|nor|isn't|wasn't|weren't|không|chưa)\b")


def _affirmed(words: str, text: str) -> bool:
    """Whether ``words`` occur in ``text`` with no denial in them or earlier in their sentence:
    a quote cut out of "were not randomly assigned" states the opposite of what it says."""
    at = text.find(words)
    if at < 0:
        return False
    start = max(text.rfind(".", 0, at), text.rfind(";", 0, at)) + 1
    return _DENIAL.search(text[start : at + len(words)]) is None


def reading_refusal(
    ws: Workspace, question_kind: str | None, claim_type: str, refs: Sequence[str]
) -> str | None:
    """Why the agent's reading of a question is refused, or None: a describe or compare question
    takes no causal claim, and each assignment ref must be a passage the stage holds."""
    if question_kind in ("describe", "compare") and claim_type == "causal":
        return f"a {question_kind} question takes claim_type association"
    if unknown := [r for r in refs if r not in readable_refs(ws)]:
        return (
            f"assignment_refs {unknown} are no passage the stage holds; cite a passage "
            "a record of the snapshot rests on, or leave them out"
        )
    return None


def has_kind(ws: Workspace, hid: str) -> bool:
    """Whether a record of what the question of ``hid`` asks is in force."""
    return in_force(held(ws), QUESTION_KIND, hid) is not None


def record_kind(ws: Workspace, h: dict[str, Any], by: str) -> list[str]:
    """Record what the question of ``h`` asks and, for an effect, how its exposure was assigned
    when the words or a passage say so (``assignment_quote``, ``assignment_refs``). The assignment
    stands only when code finds the quote in a cited passage; otherwise it is proposed, and the
    researcher confirms it (``statements``). Why any record was refused."""
    hid, refused = h["id"], []
    if kind := h.get("question_kind"):
        refused.append(
            note(
                ws,
                kind=QUESTION_KIND,
                subject=hid,
                value=kind,
                by=by,
                reason=str(h.get("kind_reason") or ""),
            )
        )
    quote, refs = str(h.get("assignment_quote") or "").strip(), list(h.get("assignment_refs") or [])
    if h.get("question_kind") == "effect" and (quote or refs):
        refused.append(
            note(
                ws,
                kind=ASSIGNMENT,
                subject=hid,
                value="random",
                by=by,
                reason=quote,
                evidence_refs=refs,
                verified=assignment_verified(ws, h, quote, refs),
            )
        )
    return [r for r in refused if r]


def record_hypothesis(ws: Workspace, h: dict[str, Any], by: str) -> list[str]:
    """Record the decisions of a stored hypothesis; why any of them was refused."""
    hid, cards = h["id"], [f"card:{c}" for c in h.get("card_ids") or []]
    requested = [f"request:{h['requested_by']}"] if h.get("requested_by") else []
    refused = [
        note(
            ws,
            kind=DIRECTION,
            subject=hid,
            value=h["prediction"],
            by=by,
            reason=str(h.get("direction_reason") or ""),
            evidence_refs=[*cards, *requested],
        ),
    ]
    refused += record_kind(ws, h, by)
    if mechanism := str(h.get("mechanism") or "").strip():
        # the sentence is both what the agent states and its reason for the basis
        refused.append(
            note(ws, kind=MECHANISM, subject=hid, value=mechanism, by=by, reason=mechanism)
        )
    margin = h.get("sesoi_suggestion") or {}
    if margin.get("value") is not None:
        refused.append(
            note(
                ws,
                kind=MARGIN,
                subject=hid,
                value=margin["value"],
                by="code",
                reason=str(margin.get("limitation") or margin.get("source") or ""),
                evidence_refs=cards,
            )
        )
    if by == "agent":
        refused.append(
            note(
                ws,
                kind=EXPLORATION_SEEN,
                subject=hid,
                value=exploration_seen(ws, h),
                by="code",
                reason="the objects holding exploration estimates of the pair that the agent had "
                "been served when the hypothesis was stored, whatever basis it filed",
                derived=True,
            )
        )
    return [r for r in refused if r] + _premises(ws, h, by)


#: The log of every exploration estimate served to the agent, one entry per object and pair
#: (``{"source", "exposure", "outcome"}``), written by code where the object is served
#: (``exploration.served``) and where a rival check's words are written.
EXPLORATION_READS = "exploration_reads"


def exploration_seen(ws: Workspace, h: dict[str, Any]) -> list[str]:
    """The objects that held exploration estimates of a pair of ``h`` and were served to the
    agent before now, sorted; empty when none was."""
    mine = set(pairs(h))
    return sorted(
        {
            str(r.get("source"))
            for r in ws.get(EXPLORATION_READS) or []
            if (r.get("exposure"), r.get("outcome")) in mine
        }
    )


def record_gaps(ws: Workspace, chosen: dict[str, Any]) -> None:
    """Record the gaps the review works on, by the researcher when they confirmed them."""
    note(
        ws,
        kind=GAP,
        subject="gaps",
        value=list(chosen.get("cells") or []),
        by="researcher" if chosen.get("confirmed") else "code",
    )


# -- the wire fields the hand-off fills from the records ------------------------------------------


def in_force(records: Sequence[Decision], kind: str, subject: str) -> Decision | None:
    return decisions.in_force(records, kind, subject)


def confounders(records: Sequence[Decision], h: dict[str, Any]) -> list[dict[str, Any]]:
    """The confounders of ``h`` as the hand-off publishes them: each third column whose record in
    force calls it a common cause of a pair, with the cards and the reason of that record and who
    stands behind it. The columns the hypothesis named come first; a column only a record names
    (the researcher's confirmed common cause) follows, so no common cause in force is lost."""
    entries = [{"name": e["name"], "column": e.get("column")} for e in h.get("confounders") or []]
    ends = {c for pair in pairs(h) for c in pair}
    for e, o in pairs(h):
        prefix = role_subject(e, o, "")
        for subject in dict.fromkeys(
            r.subject for r in records if r.kind == COVARIATE_ROLE and r.subject.startswith(prefix)
        ):
            column = subject[len(prefix) :]
            if column not in ends and column not in {x["column"] or x["name"] for x in entries}:
                entries.append({"name": column, "column": column})
    found = []
    for entry in entries:
        key = entry["column"] or entry["name"]
        held = [in_force(records, COVARIATE_ROLE, role_subject(e, o, key)) for e, o in pairs(h)]
        record = next((r for r in held if r is not None and r.value == "common_cause"), None)
        if record is None:
            continue
        refs = record.evidence_refs
        cards = [ref.removeprefix("card:") for ref in refs if ref.startswith("card:")]
        found.append(
            {
                "name": entry["name"],
                "card_ids": cards,
                **({"column": entry["column"]} if entry["column"] else {}),
                "source": "cards" if cards else "dictionary",
                "reason": record.reason,
                "by": record.by,
                "status": record.status,
            }
        )
    return found


def value_of(records: Sequence[Decision], kind: str, subject: str, default: Any = None) -> Any:
    """The value of the record in force, or ``default`` when there is none."""
    found = in_force(records, kind, subject)
    return default if found is None else found.value
