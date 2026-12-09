"""How a question or a hypothesis comes onto the record, the same for a person (a route) and an
agent (a tool): code sets the ceiling and the look, checks what the data and the cards can carry,
and refuses with the reasons (``ValueError``). A change is a new version based on the old one."""

from __future__ import annotations

from typing import Any

from logos_data.record import StudyRecord
from logos_question import cards, framing, rules, sources
from logos_question.data_view import DataView
from logos_question.falsification import falsification, pair
from logos_question.families import HYPOTHESES
from logos_question.objects import Hypothesis, Question
from logos_question.phases import THREATENED, current_hypotheses, latest


def questions(record: StudyRecord) -> list[Question]:
    return latest(list(record.items(Question)))  # type: ignore[arg-type]


def hypotheses(record: StudyRecord) -> list[Hypothesis]:
    return current_hypotheses(record)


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
    """A question proposed by ``fields["proposed_by"]``, its ceiling set by code; an agent
    proposes at most ``framing.CANDIDATES``."""
    framing.check_candidates(record, fields["proposed_by"])
    fields["sources"] = list(fields.get("sources") or [])
    sources.check(fields["sources"], record, data, fields["proposed_by"])
    return record.append(_framed(fields, data))  # type: ignore[return-value]


def revise_question(
    record: StudyRecord, data: DataView | None, question_id: str, **changes: Any
) -> Question:
    """A new version of a question with ``changes``; its ceiling is set again. A person's edit of
    an agent's words makes it ``researcher_edited``; a change of meaning loses the choice."""
    old = find(record, question_id)
    if "sources" in changes:
        changes["sources"] = list(changes["sources"] or [])
        sources.check(changes["sources"], record, data, old.proposed_by)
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
    *,
    by: str = "",
    threat_sources: dict[str, list[str]] | None = None,
) -> Question:
    """What else could explain the answer of a question (``threats``) and the rival theories,
    each with the sources it rests on (``threat_sources``: its words -> refs). An agent names a
    source for every one; every source named must be on the record."""
    question = find(record, question_id)
    if question.family not in THREATENED:
        raise ValueError(f"a {question.family} question has no rival explanation to name")
    if not threats and not rivals:
        raise ValueError("name at least one threat or rival")
    given = {k: list(v) for k, v in (threat_sources or {}).items()}
    if unknown := sorted(set(given) - set(threats) - set(rivals)):
        raise ValueError(f"sources are given for what is not named: {unknown}")
    for text in [*threats, *rivals]:
        try:
            sources.check(given.get(text, []), record, data, by)
        except ValueError as error:
            raise ValueError(f"{text!r}: {error}") from None
    return revise_question(
        record, data, question_id, threats=threats, rivals=rivals, threat_sources=given
    )


def new_hypothesis(
    record: StudyRecord, data: DataView | None, *, question_id: str, **fields: Any
) -> Hypothesis:
    """A hypothesis of a question: code computes its look from the ledger, checks its grounds and
    the sources of its theory are cards that may be cited and that its question's family takes one
    more. With a ``prediction`` on the pair of its family, code writes ``refuted_if``, its zone and
    unit, so no one words the refutation to fit; without one, the writer states it."""
    question = find(record, question_id)
    most = HYPOTHESES[question.family][1]
    held = [h for h in hypotheses(record) if h.question == question_id]
    if len(held) >= most:
        raise ValueError(f"a {question.family} question holds at most {most} hypotheses")
    grounds = list(fields.pop("grounds", None) or [])
    chain = fields.get("chain")
    theory = list((chain or {}).get("theory_grounds", []) if isinstance(chain, dict) else
                  (chain.theory_grounds if chain else []))  # fmt: skip
    if bad := cards.uncited(record, grounds + theory):
        raise ValueError(f"grounds are not kept cards with a checked quote: {bad}")
    columns = dict(fields.pop("columns", None) or {})
    if data is not None and data.version is not None:
        named = {c for cs in columns.values() for c in cs}
        if unknown := sorted(named - data.columns):
            raise ValueError(f"these columns are not in the data version: {unknown}")
    prediction = fields.get("prediction")
    if prediction is not None:
        sides = pair(question.family, columns)
        if sides is None:
            raise ValueError(
                f"a prediction needs the two columns of a {question.family} question's pair; "
                "without a pair, state refuted_if in words"
            )
        if fields.get("refuted_if"):
            raise ValueError("code writes refuted_if from the prediction: leave it out")
        sesoi = fields.get("sesoi")
        sesoi = sesoi.model_dump() if hasattr(sesoi, "model_dump") else sesoi
        made = falsification(prediction, *sides, sesoi=sesoi, causal=question.ceiling == "causal")
        fields.update(refuted_if=made["text"], zone=made["zone"], unit=made["unit"])
    elif not fields.get("refuted_if"):
        raise ValueError("a hypothesis says what result would show it wrong (refuted_if)")
    look, looked = rules.look_of(columns, data)
    hypothesis = Hypothesis(
        question=question_id, columns=columns, look=look, looked=looked, grounds=grounds, **fields
    )
    return record.append(hypothesis)  # type: ignore[return-value]
