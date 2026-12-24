"""The ethics checklist of the stage: five questions, shown with the purpose when the study touches
sensitive data or a vulnerable group (or nobody knows), looked at again at the handoff.

Ethics depends on context, so the stage warns, asks for the reason, lowers the claim and puts the
answers in the handoff; the researcher and the lecturer decide. Code adds what it can see:

- **Who can be named**: a categorical column a question uses whose levels hold few rows each, so
  a row may point to one person.
- **Claims beyond the evidence**: an exposure the researcher marked as an attribute nobody can
  change (``attribute`` decision: sex, ethnicity, age) never carries a causal claim.

Each answer is a ``Decision`` at the ``ethics`` stop whose subject is the item's key.
"""

from __future__ import annotations

from typing import Any

from logos_data.record import StudyRecord
from logos_question.data_view import DataView
from logos_question.objects import Decision, Question

ETHICS = "ethics"
#: The stop at which the researcher looks at the checklist again before the handoff.
ETHICS_REVIEW = "ethics_review"

#: The five questions: key, the question, what the system does about it.
ITEMS: tuple[tuple[str, str, str], ...] = (
    (
        "purpose",
        "Is the data allowed to be used for this purpose?",
        "compare the question with why the data was collected and what people consented to",
    ),
    (
        "identify",
        "Can a person be identified?",
        "warn about small groups; private data never leaves the place it is allowed in",
    ),
    (
        "harm",
        "Could the question harm or stigmatise a group?",
        "ask for the purpose; suggest asking about conditions that can change",
    ),
    (
        "overreach",
        "Does the conclusion go beyond the evidence?",
        "no causal claim for an attribute nobody can change; warn about the ecological fallacy",
    ),
    (
        "transparency",
        "Is it transparent what the AI proposed and what the researcher did?",
        "keep the origin of every question, hypothesis and quote, for the lecturer",
    ),
)
KEYS = tuple(key for key, _, _ in ITEMS)
#: The fewest rows per level, on average, before a level may point to one person.
MIN_ROWS_PER_LEVEL = 5


def answers(record: StudyRecord) -> dict[str, Decision]:
    """The latest answer to each item of the checklist."""
    out: dict[str, Decision] = {}
    for d in record.items(Decision):
        if d.stop == ETHICS and d.subject in KEYS:  # type: ignore[attr-defined]
            out[d.subject] = d  # type: ignore[attr-defined,assignment]
    return out


def warnings(record: StudyRecord, questions: list[Question], data: DataView | None) -> list[str]:
    """What code sees that the researcher should weigh: small groups, and causal claims on an
    attribute."""
    out = []
    used = sorted({c for q in questions for cols in q.targets.values() for c in cols})
    if data is not None and data.rows:
        for column in used:
            levels = data.distinct.get(column)
            if levels and levels > 1 and data.rows / levels < MIN_ROWS_PER_LEVEL:
                out.append(
                    f"{column}: {levels} levels for {data.rows} rows; a level may point to one "
                    "person"
                )
    marked = data.attributes if data is not None else frozenset()
    for q in questions:
        if q.family == "effect" and marked & set(q.targets.get("exposure", [])):
            out.append(
                f"'{q.text}' treats an attribute nobody can change as a cause: the claim stays "
                "below causal; ask about conditions that can change instead"
            )
    return out


def checklist(
    record: StudyRecord, questions: list[Question], data: DataView | None
) -> dict[str, Any]:
    """The checklist as the researcher sees it: each item with its answer and whether they knew
    it (``known``: false when they did not, and the recommended option applied as the assistant's
    decision), their look at the whole list, and the warnings, an item nobody knew among them."""
    given = answers(record)
    unknown = [
        f"{key}: the researcher does not know ({text}); {given[key].choice!r} applies as the "
        "assistant's decision until they do"
        for key, text, _ in ITEMS
        if key in given and not given[key].known  # type: ignore[attr-defined]
    ]
    reviews = [
        {"decision": d.id, "answer": d.choice, "known": d.known}  # type: ignore[attr-defined]
        for d in record.items(Decision)
        if d.stop == ETHICS_REVIEW  # type: ignore[attr-defined]
    ]
    return {
        "items": [
            {
                "key": key,
                "question": text,
                "system": does,
                "answered": key in given,
                "known": given[key].known if key in given else None,  # type: ignore[attr-defined]
                "answer": given[key].choice if key in given else None,
            }
            for key, text, does in ITEMS
        ],
        # the researcher's look at the whole list before the handoff: it stands for a study that
        # touches no sensitive data, whose items are not asked one by one
        "review": reviews[-1] if reviews else None,
        "warnings": [*warnings(record, questions, data), *unknown],
    }


def complete(record: StudyRecord) -> bool:
    return set(answers(record)) == set(KEYS)


def reviewed(record: StudyRecord) -> bool:
    return any(d.stop == ETHICS_REVIEW for d in record.items(Decision))  # type: ignore[attr-defined]
