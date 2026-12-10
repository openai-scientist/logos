"""The ethics checklist of the stage: five questions, shown when the study touches sensitive
data or a vulnerable group (or nobody knows), each asked of whoever can answer it, when they can:

- **About the data** (``purpose``, ``identify``): asked of the requester on the handoff form, who
  holds the data. Code proposes what it can see for ``identify``; where the data came from and
  what people consented to only a person knows. They close the frame phase.
- **About the question** (``harm``, ``overreach``): asked in the stage once a question exists;
  nobody can say before. They close the handoff.
- **About the work** (``transparency``): answered by the system, which keeps the origin of every
  question, hypothesis and quote.

Ethics depends on context, so the stage warns, asks for the reason, lowers the claim and puts the
answers in the handoff; the researcher and the lecturer decide. Code adds what it can see:

- **Who can be named**: a categorical column a question uses whose levels hold few rows each, so
  a row may point to one person.
- **Claims beyond the evidence**: an exposure the researcher marked as an attribute nobody can
  change (``attribute`` decision: sex, ethnicity, age) never carries a causal claim.

Each answer is a ``Decision`` at the ``ethics`` stop whose subject is the item's key.
"""

from __future__ import annotations

from collections.abc import Iterable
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
        "Where does the data come from, and may it be used for this purpose?",
        "compare the use with why the data was collected and what people consented to",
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
#: The items about the data, asked of the person who holds it, on the handoff form.
DATA_KEYS = ("purpose", "identify")
#: The items about the question, asked in the stage once a question exists.
QUESTION_KEYS = ("harm", "overreach")
#: The item the system answers itself.
SYSTEM_KEYS = ("transparency",)
SYSTEM_ANSWER = "the system keeps the origin of every question, hypothesis and quote"
WHEN = {
    **dict.fromkeys(DATA_KEYS, "data"),
    **dict.fromkeys(QUESTION_KEYS, "question"),
    **dict.fromkeys(SYSTEM_KEYS, "system"),
}
#: Words in a column's name that mark it as naming a person.
IDENTIFIERS = ("name", "ten", "ho_ten", "mssv", "student_id", "phone", "sdt", "email", "cccd",
               "cmnd", "address", "dia_chi")  # fmt: skip
#: The fewest rows per level, on average, before a level may point to one person.
MIN_ROWS_PER_LEVEL = 5
#: The role of a value measured on a row (a radius, a score): nearly every row holds its own
#: value, yet it names nobody, so it is not read for small groups.
MEASURE = "measure"


def small_groups(data: DataView, columns: Iterable[str]) -> list[str]:
    """The ``columns`` whose levels hold fewer than ``MIN_ROWS_PER_LEVEL`` rows on average, a
    measured value left out: a level of a group (a hometown, a faculty) may point to a person."""
    out = []
    for column in sorted(columns):
        levels = data.distinct.get(column)
        role = data.confirmed.get(column) or data.roles.get(column)
        if role == MEASURE or not data.rows or not levels or levels < 2:
            continue
        if data.rows / levels < MIN_ROWS_PER_LEVEL:
            out.append(column)
    return out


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
    if data is not None:
        for column in small_groups(data, used):
            levels = data.distinct[column]
            out.append(f"{column}: {levels} levels for {data.rows} rows; a level may point to one "
                       "person")  # fmt: skip
    marked = data.attributes if data is not None else frozenset()
    for q in questions:
        if q.family == "effect" and marked & set(q.targets.get("exposure", [])):
            out.append(
                f"'{q.text}' treats an attribute nobody can change as a cause: the claim stays "
                "below causal; ask about conditions that can change instead"
            )
    return out


def identify_seen(data: DataView | None) -> dict[str, Any]:
    """What code sees about ``identify``, proposed to the requester to confirm or correct:
    columns whose name marks a person, and columns whose levels hold few rows each."""
    if data is None:
        return {"identifiers": [], "small_groups": [], "text": ""}
    words = [c for c in sorted(data.columns) if any(w in c.lower().split("_") or c.lower() == w
                                                    for w in IDENTIFIERS)]  # fmt: skip
    small = small_groups(data, data.columns)
    parts = [
        f"columns that may name a person: {', '.join(words)}"
        if words
        else "no column looks like a name, id, phone or email"
    ]
    if small:
        parts.append(f"groups of fewer than {MIN_ROWS_PER_LEVEL} rows in: {', '.join(small)}")
    return {"identifiers": words, "small_groups": small, "text": "; ".join(parts)}


def checklist(
    record: StudyRecord, questions: list[Question], data: DataView | None
) -> dict[str, Any]:
    """The checklist as the researcher sees it: each item with its answer, and the warnings."""
    given = answers(record)
    return {
        "items": [
            {
                "key": key,
                "question": text,
                "system": does,
                "when": WHEN[key],
                "answered": key in given or key in SYSTEM_KEYS,
                "answer": given[key].choice
                if key in given
                else (SYSTEM_ANSWER if key in SYSTEM_KEYS else None),
            }
            for key, text, does in ITEMS
        ],
        "warnings": warnings(record, questions, data),
    }


def complete(record: StudyRecord) -> bool:
    """The items about the data are answered: they close the frame phase."""
    return set(DATA_KEYS) <= set(answers(record))


def reviewed(record: StudyRecord) -> bool:
    """The items about the question are answered, now that there is one: they close the handoff."""
    return set(QUESTION_KEYS) <= set(answers(record))
