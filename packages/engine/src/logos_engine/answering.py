"""What a researcher's answer lets a record say in their name, and which answer runs now.

A decision ``by="researcher"`` names the answer it rests on (``decisions.record``), and the answer
says what it decides: each option of a question carries ``sets``, the ``(kind, subject, value)``
that choosing it settles. The record is theirs only for what the chosen option sets, or, for their
own words, only when the record carries those words (``refusal``).

A ``Workspace.put`` as ``Actor.user`` is written as the agent's unless it is given the answer it
rests on, and the same ``refusal`` that decides a decision decides it. ``under_answer`` opens a
scope with the id of the answer the running action stands on (``current_answer_ref``) for the code
that records a decision under it; the write path of the workspace never reads it."""

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Protocol

from logos_contract.handoff_decisions import ANY_VALUE
from pydantic import BaseModel

__all__ = [
    "OptionSets",
    "current_answer_ref",
    "refusal",
    "under_answer",
]

#: The id of the researcher answer that lets the running code go on; empty when none did.
current_answer_ref: ContextVar[str] = ContextVar("answer_ref", default="")


@contextmanager
def under_answer(ref: str) -> Iterator[None]:
    """Run code on behalf of the researcher answer ``ref``; an empty ``ref`` changes nothing
    (no researcher answered, so the scope stays as it was)."""
    if not ref:
        yield
        return
    token = current_answer_ref.set(ref)
    try:
        yield
    finally:
        current_answer_ref.reset(token)


class OptionSets(BaseModel):
    """One thing choosing an option decides: the ``value`` of a decision of ``kind`` on
    ``subject``. ``ANY_VALUE`` as the subject or the value says the choice decides whatever the
    deliverable it approves holds there (a plan a lock approves, roles confirmed as they stand)."""

    kind: str
    subject: str = ANY_VALUE
    value: Any = ANY_VALUE


class Answered(Protocol):
    by: str
    text: str
    sets: Sequence[OptionSets]


#: The prefixes of an answer ref a record by the researcher may rest on: the gate they answered,
#: or their own words.
ANSWER_REFS = ("gate:", "quote:")


def _words(text: Any) -> str:
    return " ".join(str(text).casefold().split())


def _covers(item: OptionSets, kind: str, subject: str, value: Any) -> bool:
    return (
        item.kind == kind
        and item.subject in (subject, ANY_VALUE)
        and (item.value == ANY_VALUE or item.value == value)
    )


def _verbatim(said: str, candidates: Sequence[Any]) -> bool:
    heard = _words(said)
    return bool(heard) and any((c := _words(x)) and c in heard for x in candidates if x)


def refusal(
    ref: str,
    kind: str,
    subject: str,
    value: Any,
    *,
    answer: Answered | None = None,
    said: str = "",
    quote: str = "",
) -> str | None:
    """Why the answer ``ref`` does not let the researcher own the decision ``(kind, subject,
    value)``; None when it does. ``ref`` is ``gate:<id>`` or ``quote:<what>``. A ``gate:`` ref
    holds only with the ``answer`` of that gate, the researcher's own: an option that declares
    what it ``sets`` allows that and nothing else, and one that declares nothing allows the record
    it was asked for. Their typed words allow a record that holds them. A
    ``quote:`` ref rests on ``said``, their words (the answer's text when not given), and ``quote``
    (the value when it is words) must be in those words as they wrote them."""
    if answer is not None and answer.by != "researcher":
        return f"the answer was the {answer.by}'s, not the researcher's"
    if not ref.startswith(ANSWER_REFS):
        return f"{ref or 'no answer'!r} is not a gate answer of the researcher or their own words"
    gate = ref.startswith("gate:")
    if gate and answer is None:
        return f"{ref!r} is a gate ref with no answer of that gate to check it against"
    typed = said
    if answer is not None:
        if gate and getattr(answer, "gate_id", "") and ref != f"gate:{answer.gate_id}":
            return f"{ref!r} is not the gate this answer was given at"
        if answer.sets:
            if any(_covers(s, kind, subject, value) for s in answer.sets):
                return None
            shown = ", ".join(f"{s.kind}:{s.subject}={s.value}" for s in answer.sets)
            return f"the option they chose decides {shown}, not {kind}:{subject}={value}"
        if gate:
            return None  # an option that sets nothing leaves the answer to the record it backs
        typed = typed or answer.text
    if not typed.strip():
        return "the option they chose sets nothing and they typed no words"
    words = [quote, value if isinstance(value, str) else ""]
    if _verbatim(typed, words):
        return None
    return "their words are not in the record as they wrote them"
