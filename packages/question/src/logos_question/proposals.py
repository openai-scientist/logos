"""How a question or a hypothesis comes onto the record, the same for a person (a route) and an
agent (a tool): code sets the ceiling and the look, checks what the data and the cards can carry,
and refuses with the reasons (``ValueError``). A change is a new version based on the old one."""

from __future__ import annotations

from typing import Any

from logos_data.record import StudyRecord
from logos_question import cards, rules
from logos_question.data_view import DataView
from logos_question.families import HYPOTHESES
from logos_question.objects import Hypothesis, Question
from logos_question.phases import THREATENED, latest


def questions(record: StudyRecord) -> list[Question]:
    return latest(list(record.items(Question)))  # type: ignore[arg-type]


def hypotheses(record: StudyRecord) -> list[Hypothesis]:
    return latest(list(record.items(Hypothesis)))  # type: ignore[arg-type]


def find(record: StudyRecord, question_id: str) -> Question:
    for item in questions(record):
        if item.id == question_id:
            return item
    raise ValueError(f"no question {question_id}: name the latest version of a question")


def _framed(fields: dict[str, Any], data: DataView | None) -> Question:
    claim, reasons = rules.ceiling(fields["family"], data)
    question = Question(**{**fields, "ceiling": claim, "ceiling_reasons": reasons})
    if problems := rules.question_problems(question, data):
        raise ValueError("; ".join(problems))
    return question


def new_question(record: StudyRecord, data: DataView | None, **fields: Any) -> Question:
    """A question proposed by ``fields["proposed_by"]``, its ceiling set by code."""
    return record.append(_framed(fields, data))  # type: ignore[return-value]


def revise_question(
    record: StudyRecord, data: DataView | None, question_id: str, **changes: Any
) -> Question:
    """A new version of a question with ``changes``; its ceiling is set again. A person's edit of
    an agent's words makes it ``researcher_edited``; a change of meaning loses the choice."""
    old = find(record, question_id)
    fields = old.model_dump(exclude={"id", "version", "based_on", "ceiling", "ceiling_reasons"})
    fields.update(changes)
    if set(changes) & {"text", "family", "targets", "population", "unit"}:
        fields["chosen_by"], fields["main"] = None, False
    fields.update(version=old.version + 1, based_on=[old.id])
    return record.append(_framed(fields, data))  # type: ignore[return-value]


def name_threats(
    record: StudyRecord,
    data: DataView | None,
    question_id: str,
    threats: list[str],
    rivals: list[str],
) -> Question:
    """What else could explain the answer of a question (``threats``) and the rival theories."""
    question = find(record, question_id)
    if question.family not in THREATENED:
        raise ValueError(f"a {question.family} question has no rival explanation to name")
    if not threats and not rivals:
        raise ValueError("name at least one threat or rival")
    return revise_question(record, data, question_id, threats=threats, rivals=rivals)


def new_hypothesis(
    record: StudyRecord, data: DataView | None, *, question_id: str, **fields: Any
) -> Hypothesis:
    """A hypothesis of a question: code computes its look from the ledger, checks its grounds are
    cards that may be cited and that its question's family takes one more."""
    question = find(record, question_id)
    most = HYPOTHESES[question.family][1]
    held = [h for h in hypotheses(record) if h.question == question_id]
    if len(held) >= most:
        raise ValueError(f"a {question.family} question holds at most {most} hypotheses")
    grounds = list(fields.pop("grounds", None) or [])
    if bad := cards.uncited(record, grounds):
        raise ValueError(f"grounds are not kept cards with a checked quote: {bad}")
    columns = dict(fields.pop("columns", None) or {})
    if data is not None and data.version is not None:
        named = {c for cs in columns.values() for c in cs}
        if unknown := sorted(named - data.columns):
            raise ValueError(f"these columns are not in the data version: {unknown}")
    look, looked = rules.look_of(columns, data)
    hypothesis = Hypothesis(
        question=question_id, columns=columns, look=look, looked=looked, grounds=grounds, **fields
    )
    return record.append(hypothesis)  # type: ignore[return-value]
