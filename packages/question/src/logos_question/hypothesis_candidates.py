"""Early possible answers, with provenance, before a formal hypothesis is justified."""

from __future__ import annotations

import unicodedata
from typing import Annotated, Any

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from logos_data.record import StudyRecord
from logos_question import cards, independent, rules
from logos_question.data_view import DataView, evidence_ids, package_ids
from logos_question.objects import (
    Decision,
    EvidenceFinding,
    Hypothesis,
    HypothesisCandidate,
    Question,
    SourceCard,
)

Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=4000)]
Identifier = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=200)]


class CandidateColumnRole(BaseModel):
    """Columns used for one named role in a possible explanation."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    role: Identifier
    columns: list[Identifier] = Field(min_length=1, max_length=100)


class CandidateInput(BaseModel):
    """An idea of what the answer could be: a line is enough."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    statement: Text
    distinguishes: str = Field(
        default="",
        max_length=4000,
        description="What would come out differently in the data if this is what is going on."
    )
    mechanism: str = Field(default="", max_length=4000, description="How it would come about.")
    refs: list[Identifier] = Field(default_factory=list, max_length=100)
    revises: Identifier | None = None
    columns: list[CandidateColumnRole] = Field(default_factory=list, max_length=100)


def _questions(record: StudyRecord) -> dict[str, Question]:
    return {item.id: item for item in record.items(Question) if isinstance(item, Question)}


def _current(record: StudyRecord, questions: dict[str, Question]) -> dict[str, Question]:
    gone = {ref for item in questions.values() for ref in item.based_on}
    gone |= rules.withdrawn(list(record.items(Decision)))
    return {key: item for key, item in questions.items() if key not in gone}


def _same_meaning(left: Question, right: Question) -> bool:
    return all(getattr(left, field) == getattr(right, field) for field in rules.MEANING)


def _lineage(question: Question, questions: dict[str, Question], corrected: set[str]) -> set[str]:
    """Only traverse predecessor links that preserve the question's meaning, or that a person
    approved as a correction of it."""
    seen: set[str] = set()
    pending = [question]
    while pending:
        item = pending.pop()
        if item.id in seen:
            continue
        seen.add(item.id)
        pending.extend(
            questions[ref]
            for ref in item.based_on
            if ref in questions and (ref in corrected or _same_meaning(item, questions[ref]))
        )
    return seen


def _line(question: Question, questions: dict[str, Question]) -> set[str]:
    """The question and every version it came from: an idea stays with its question as the reading
    changes the words."""
    seen: set[str] = set()
    pending = [question.id]
    while pending:
        if (key := pending.pop()) in questions and key not in seen:
            seen.add(key)
            pending.extend(questions[key].based_on)
    return seen


def latest_of(record: StudyRecord, question_id: str, among: list[Question]) -> Question | None:
    """The question of ``among`` that ``question_id`` became with its meaning kept (naming a
    threat makes a new version): an agent that still holds the old id means this one."""
    held = {q.id: q for q in record.items(Question)}
    corrected = rules.corrected(list(record.items(Decision)))
    return next((q for q in among if question_id in _lineage(q, held, corrected)), None)


def _references(record: StudyRecord) -> dict[str, list[str]]:
    sources = {item.id: item for item in cards.citable(record)}
    refs = {key: [key] for key in sources}
    refs |= {key: [key] for key in evidence_ids(record)}
    for item in record.items(EvidenceFinding):
        if isinstance(item, EvidenceFinding) and item.card in sources:
            refs[item.id] = list(dict.fromkeys([item.id, item.card, *item.based_on]))
    return refs


def _normalized(statement: str) -> str:
    return " ".join(unicodedata.normalize("NFC", statement).casefold().split())


def _held(record: StudyRecord) -> dict[str, HypothesisCandidate]:
    return {
        item.id: item
        for item in record.items(HypothesisCandidate)
        if isinstance(item, HypothesisCandidate)
    }


def _superseded(held: dict[str, HypothesisCandidate]) -> set[str]:
    return {ref for item in held.values() for ref in item.based_on if ref in held}


def propose(
    record: StudyRecord,
    data: DataView | None,
    question_id: str,
    candidate: CandidateInput,
    *,
    by: str,
) -> HypothesisCandidate:
    """Save one draft, on a current question or on none yet. The same statement again
    is the draft it was, or its next version when it says more."""
    questions = _questions(record)
    current = _current(record, questions)
    question = current.get(question_id) or latest_of(record, question_id, list(current.values()))
    if question is None and question_id:
        raise ValueError(
            f"{question_id} is no current question: name one of {', '.join(current) or 'none yet'}"
        )
    refs = _references(record)
    line = {"", *(_line(question, questions) if question else ())}
    held = {key: item for key, item in _held(record).items() if item.question in line}
    superseded = _superseded(held)
    columns: dict[str, list[str]] = {}
    for entry in candidate.columns:
        columns[entry.role] = list(dict.fromkeys([*columns.get(entry.role, []), *entry.columns]))
    payload = {
        **candidate.model_dump(exclude={"revises"}),
        "columns": columns,
        "refs": independent.opened(record, data, candidate.refs),
    }
    predecessor = held.get(candidate.revises) if candidate.revises else None
    said = _normalized(candidate.statement)
    same = next((i for i in [*held.values()][::-1] if _normalized(i.statement) == said), None)
    if same is not None and not candidate.revises:
        more = {k: v for k, v in payload.items() if v and k != "statement"}
        if same.model_dump(include=set(more)) == more:
            return same
        if same.id not in superseded:  # what this one leaves out stays as it was
            predecessor, payload = same, {**same.model_dump(include=set(payload)), **more}
    payload["columns"] = columns = payload["columns"] or (question.targets if question else {})
    if candidate.revises:
        if predecessor is None:
            raise ValueError("Revise a current candidate of this question.")
        for item in held.values():
            if predecessor.id in item.based_on and item.model_dump(include=set(payload)) == payload:
                return item
        if predecessor.id in superseded:
            raise ValueError("Revise a current candidate, not a superseded version.")
    if data is not None and data.version is not None:
        named = {column for values in columns.values() for column in values}
        if unknown := sorted(named - data.columns):
            raise ValueError(f"These columns are not in the data version: {unknown}")
    if predecessor and same and same.id != predecessor.id and same.id not in superseded:
        raise ValueError("The revised statement already belongs to another current candidate.")
    look, looked = rules.look_of(columns, data)
    cited = [ref for key in payload["refs"] for ref in refs.get(key, [])]
    bases = [*([question.id] if question else []), *cited, *looked]
    return record.append(  # type: ignore[return-value]
        HypothesisCandidate(
            **payload,
            question=question.id if question else "",
            look=look,
            looked=looked,
            proposed_by=by,
            version=predecessor.version + 1 if predecessor else 1,
            based_on=list(dict.fromkeys([*bases, *([predecessor.id] if predecessor else [])])),
        )
    )


def literature_of(record: StudyRecord, item: HypothesisCandidate) -> list[dict[str, Any]]:
    """What the kept papers' own results say about a candidate or an earlier version of it."""
    sources = {c.id: c for c in cards.citable(record)}
    line = {item.id, *item.based_on}
    return [
        {"finding": f.id, "paper": sources[f.card].title, **b.model_dump(exclude={"candidate"})}
        for f in record.items(EvidenceFinding)
        if isinstance(f, EvidenceFinding) and f.card in sources
        for b in f.bears_on
        if b.candidate in line
    ]


def view(record: StudyRecord, question_id: str | None = None) -> list[dict[str, Any]]:
    """Show current and historical candidates, each under its question as it is worded now."""
    questions = _questions(record)
    current = _current(record, questions)
    resolved = {ref: item.id for item in current.values() for ref in _line(item, questions)}
    refs = _references(record)
    sources = {i.id for kind in (SourceCard, EvidenceFinding) for i in record.items(kind)}
    other = (independent.known_ids(record, None, None) | package_ids(record)) - sources
    held = _held(record)
    superseded = _superseded(held)
    result = []
    for item in held.values():
        question = resolved.get(item.question, item.question)
        is_current = (not question or question in current) and item.id not in superseded
        if question_id is not None and (
            question_id not in (question, item.question) or not is_current
        ):
            continue
        stale = [r for r in item.refs if r not in refs and r not in other
                 and not independent.CONTEXT_REF.fullmatch(r)
                 and not r.startswith(independent.COLUMN)]  # fmt: skip
        result.append(
            {
                **item.model_dump(mode="json"),
                "question": question,
                "original_question": item.question,
                "current": is_current,
                "superseded": item.id in superseded,
                "ceiling": questions[question].ceiling if question in questions else None,
                "stale_refs": stale,
                **({"literature": said} if (said := literature_of(record, item)) else {}),
                "grounding": "stale" if stale else "cited" if item.refs else "unreferenced",
                "assurance_note": (
                    "Exploratory candidate; causal confirmation is not established. "
                    + (
                        "Generated after a recorded look; remains exploratory."
                        if item.look == "after"
                        else "No recorded look at the relation it names."
                    )
                ),
            }
        )
    return result


def ungrown(record: StudyRecord, question_id: str) -> list[dict[str, Any]]:
    """The current candidates of the question, or of none yet, no hypothesis grew from: the other
    explanations a study thought of, which stay out of its test unless somebody takes them up."""
    grown = {ref for h in record.items(Hypothesis) for ref in h.based_on}  # type: ignore[attr-defined]
    drafts = [*view(record, question_id), *(c for c in view(record) if not c["question"])]
    return [c for c in drafts if c["current"] and not {c["id"], *c["based_on"]} & grown]
