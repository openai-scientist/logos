"""Early possible answers, with provenance, before a formal hypothesis is justified."""

from __future__ import annotations

import unicodedata
from typing import Annotated, Any

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from logos_data.record import StudyRecord
from logos_question import cards, rules
from logos_question.data_view import DataView, evidence_ids
from logos_question.objects import (
    Decision,
    EvidenceFinding,
    Hypothesis,
    HypothesisCandidate,
    Question,
)

Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=4000)]
Identifier = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=200)]


class CandidateColumnRole(BaseModel):
    """Columns used for one named role in a possible explanation."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    role: Identifier
    columns: list[Identifier] = Field(min_length=1, max_length=100)


class CandidateInput(BaseModel):
    """The writer's proposed explanation and a way to distinguish and check it."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    statement: Text
    mechanism: Text
    expected_observation: Text
    distinguishes: Text
    check: Text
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
    candidates: list[CandidateInput],
    *,
    by: str,
) -> list[HypothesisCandidate]:
    """Save exploratory candidates for a current question; retries reuse existing statements."""
    questions = _questions(record)
    current = _current(record, questions)
    question = current.get(question_id) or latest_of(record, question_id, list(current.values()))
    if question is None:
        raise ValueError(
            f"{question_id} is no current question: name one of {', '.join(current) or 'none yet'}"
        )
    if not candidates:
        raise ValueError("Propose at least one exploratory candidate.")
    if not by.strip():
        raise ValueError("Identify who proposed the exploratory candidates.")
    refs = _references(record)
    lineage = _lineage(question, questions, rules.corrected(list(record.items(Decision))))
    held = {key: item for key, item in _held(record).items() if item.question in lineage}
    original_ids = set(held)
    superseded = _superseded(held)
    # Validate the entire batch before writing any entry.
    prepared = []
    for candidate in candidates:
        columns_by_role = {entry.role: entry.columns for entry in candidate.columns}
        if len(columns_by_role) != len(candidate.columns):
            raise ValueError("Name each column role only once per exploratory candidate.")
        columns = columns_by_role or question.targets
        payload = {
            **candidate.model_dump(exclude={"revises"}),
            "columns": columns,
            "refs": list(dict.fromkeys(candidate.refs)),
        }
        predecessor = held.get(candidate.revises) if candidate.revises else None
        if candidate.revises:
            if predecessor is None:
                raise ValueError("Revise a current candidate of the same question meaning.")
            replay = next(
                (
                    item
                    for item in held.values()
                    if predecessor.id in item.based_on
                    and item.model_dump(include=set(payload)) == payload
                ),
                None,
            )
            if replay is not None:
                prepared.append(replay)
                continue
            if predecessor.id in superseded:
                raise ValueError("Revise a current candidate, not a superseded version.")
        if bad := sorted(set(candidate.refs) - refs.keys()):
            raise ValueError(
                "References must be currently citable cards, evidence findings, or analyses, "
                f"findings and patterns of the data handoff: {bad}"
            )
        if data is not None and data.version is not None:
            named = {column for values in columns.values() for column in values}
            if unknown := sorted(named - data.columns):
                raise ValueError(f"These columns are not in the data version: {unknown}")
        look, looked = rules.look_of(columns, data)
        existing = next(
            (
                item
                for item in reversed(list(held.values()))
                if (predecessor is None or item.id not in superseded)
                and _normalized(item.statement) == _normalized(candidate.statement)
                and (predecessor is None or item.id != predecessor.id)
            ),
            None,
        )
        if existing is not None:
            if predecessor is not None:
                raise ValueError(
                    "The revised statement already belongs to another current candidate."
                )
            prepared.append(existing)
            continue
        item = HypothesisCandidate(
            **payload,
            question=question.id,
            look=look,
            looked=looked,
            proposed_by=by,
            version=predecessor.version + 1 if predecessor else 1,
            based_on=list(
                dict.fromkeys(
                    [
                        question.id,
                        *(ref for key in candidate.refs for ref in refs[key]),
                        *looked,
                        *([predecessor.id] if predecessor else []),
                    ]
                )
            ),
        )
        held[item.id] = item
        if predecessor is not None:
            superseded.add(predecessor.id)
        prepared.append(item)
    for item in prepared:
        if item.id not in original_ids:
            record.append(item)
            original_ids.add(item.id)
    return prepared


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
    """Show current and historical candidates without transferring changed RQ meanings."""
    questions = _questions(record)
    current = _current(record, questions)
    corrected = rules.corrected(list(record.items(Decision)))
    resolved = {ref: item.id for item in current.values()
                for ref in _lineage(item, questions, corrected)}  # fmt: skip
    refs = _references(record)
    held = _held(record)
    superseded = _superseded(held)
    result = []
    for item in held.values():
        question = resolved.get(item.question, item.question)
        is_current = question in current and item.id not in superseded
        if question_id is not None and (
            question_id not in (question, item.question) or not is_current
        ):
            continue
        stale = [ref for ref in item.refs if ref not in refs]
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
                        else "No recorded look at its named columns."
                    )
                ),
            }
        )
    return result


def ungrown(record: StudyRecord, question_id: str) -> list[dict[str, Any]]:
    """The current candidates of the question no hypothesis grew from: the other explanations a
    study thought of, which stay out of its test unless somebody takes them up."""
    grown = {ref for h in record.items(Hypothesis) for ref in h.based_on}  # type: ignore[attr-defined]
    return [c for c in view(record, question_id) if not {c["id"], *c["based_on"]} & grown]
