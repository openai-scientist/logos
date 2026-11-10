"""The investigation tasks: a question about what a column means, with an answer from a document.

Every answer comes from outside the project: the wording of the public Stack Overflow 2025
questionnaire. A hand-written task carries the sentence that gives its answer and ``check`` fails
when that sentence is not in the pinned document. A pair task asks whether two columns answer the
same question, and its answer is whether the questionnaire gives them one question id.

What the bank cannot settle: who was asked a question when only a skip rule says so (the wording
alone does not), and the real unit of a derived column the questionnaire does not list.
"""

from __future__ import annotations

import hashlib
import json
import random
from collections import Counter
from typing import Literal

from pydantic import BaseModel, ConfigDict, model_validator

from logos_eval.agent_investigation.schema import Row, quoted

Kind = Literal["population", "blank_meaning", "scale_direction", "currency", "same_question"]
KINDS: tuple[Kind, ...] = (
    "population", "blank_meaning", "scale_direction", "currency", "same_question"
)  # fmt: skip
SOURCE = "Stack Overflow Developer Survey 2025, schema.csv"
PAIR_SEED = 20261109
PAIRS_PER_ANSWER = 9

_ROLE = "people with a current professional developer role"
_ANY_JOB = "people with any current job"
_WHO = [_ROLE, _ANY_JOB, "everyone who answered", "students"]
_BLANK = ["zero", "declined to answer", "unknown", "not asked"]
_RANK = ["1 is the most important", "1 is the least important"]
_MONEY = ["each person's own currency", "US dollars", "euros"]
_YES_NO = ["yes", "no"]


class Task(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    kind: Kind
    columns: list[str]
    question: str
    options: list[str]
    answer: str
    source: str = SOURCE
    quote: str | None = None

    @model_validator(mode="after")
    def _well_formed(self) -> Task:
        if self.answer not in self.options:
            raise ValueError(f"{self.id}: the answer is not one of the options")
        if len(set(self.options)) != len(self.options):
            raise ValueError(f"{self.id}: an option is listed twice")
        if self.kind != "same_question" and not self.quote:
            raise ValueError(f"{self.id}: an answer needs the sentence that gives it")
        return self


def _who(column: str, quote: str, answer: str) -> Task:
    return Task(
        id=f"population-{column}",
        kind="population",
        columns=[column],
        question=f"Which respondents does the question behind column {column} ask?",
        options=_WHO,
        answer=answer,
        quote=quote,
    )


def _blank(column: str, quote: str, answer: str) -> Task:
    return Task(
        id=f"blank-{column}",
        kind="blank_meaning",
        columns=[column],
        question=f"What does an empty cell in column {column} mean?",
        options=_BLANK,
        answer=answer,
        quote=quote,
    )


def _rank(column: str, quote: str) -> Task:
    return Task(
        id=f"scale-{column}",
        kind="scale_direction",
        columns=[column],
        question=f"Column {column} holds the rank a respondent gave an item. Which end is it?",
        options=_RANK,
        answer=_RANK[0],
        quote=quote,
    )


def _pair(a: str, b: str, same: bool) -> Task:
    return Task(
        id=f"pair-{a}-{b}",
        kind="same_question",
        columns=[a, b],
        question=f"Do columns {a} and {b} answer the same question of the questionnaire?",
        options=_YES_NO,
        answer="yes" if same else "no",
    )


#: Written by hand. The quote is a sentence of the wording of the first column.
HAND: tuple[Task, ...] = (
    _who("JobSat", "How satisfied are you in your current professional developer role?", _ROLE),
    _who("AIThreat", "Do you believe AI is a threat to your current job?", _ANY_JOB),
    _who("Industry", "What industry do you work for in?", _ANY_JOB),
    _who(
        "PurchaseInfluence",
        "at your organization or sole proprietor job in the past year",
        _ANY_JOB,
    ),
    _who("OrgSize", "Approximately how many people are employed by your employer?", _ANY_JOB),
    _blank("WorkExp", "If your answer is '0', please leave blank.", "zero"),
    _blank(
        "CompTotal",
        "If you prefer not to answer, please leave the box empty.",
        "declined to answer",
    ),
    _rank("JobSatPoints_1", "so that the first is the most important, last is least important"),
    _rank("TechEndorse_1", "(most to least important)"),
    _rank("TechOppose_1", "(most to least important)"),
    _rank(
        "SO_Actions_1",
        "so the first activity is what most interests you and last is your least interested "
        "activity",
    ),
    Task(
        id="currency-CompTotal",
        kind="currency",
        columns=["CompTotal"],
        question="In which currency is a pay amount in column CompTotal written?",
        options=_MONEY,
        answer=_MONEY[0],
        quote="in terms of your day-to-day currency",
    ),
    _pair("WorkExp", "YearsCode", same=False),
)


def _pairs(rows: dict[str, Row]) -> list[Task]:
    """Pairs of single-answer columns drawn with a fixed seed: columns of one question block that
    share a question id (yes), and columns that look alike but belong to two questions (no)."""
    blocks: dict[str, list[str]] = {}
    for row in rows.values():
        if row.type == "RO" and not row.qname.endswith("_TEXT"):  # a write-in box is no item
            blocks.setdefault(row.qid, []).append(row.qname)
    rng = random.Random(PAIR_SEED)
    yes: list[tuple[str, str]] = []
    for names in blocks.values():
        names = sorted(names)
        yes += [(a, b) for i, a in enumerate(names) for b in names[i + 1 :]]
    items = sorted(name for names in blocks.values() for name in names)
    no = [
        (a, b)
        for a in items
        for b in items
        if a < b and rows[a].qid != rows[b].qid and a.split("_")[-1] == b.split("_")[-1]
    ]
    return [
        *(_pair(a, b, same=True) for a, b in rng.sample(yes, PAIRS_PER_ANSWER)),
        *(_pair(a, b, same=False) for a, b in rng.sample(no, PAIRS_PER_ANSWER)),
    ]


def bank(rows: dict[str, Row]) -> list[Task]:
    """The whole bank over the questionnaire ``rows``, checked."""
    tasks = [*HAND, *_pairs(rows)]
    ids = [t.id for t in tasks]
    if len(set(ids)) != len(ids):
        raise ValueError("two tasks have one id")
    problems = check(tasks, rows)
    if problems:
        raise ValueError("; ".join(problems))
    return tasks


def check(tasks: list[Task], rows: dict[str, Row]) -> list[str]:
    """What is wrong with ``tasks`` against the document: a column or a quote that is not in it,
    or a pair whose answer disagrees with the question ids."""
    problems = []
    for task in tasks:
        missing = [c for c in task.columns if c not in rows]
        if missing:
            problems.append(f"{task.id}: not in the questionnaire: {', '.join(missing)}")
            continue
        if task.kind == "same_question":
            same = rows[task.columns[0]].qid == rows[task.columns[1]].qid
            if task.answer != ("yes" if same else "no"):
                problems.append(f"{task.id}: the answer disagrees with the question ids")
        elif task.quote and not quoted(rows, task.columns[0], task.quote):
            problems.append(f"{task.id}: the quote is not in the wording of {task.columns[0]}")
    return problems


def digest(tasks: list[Task]) -> str:
    """The SHA-256 of the bank: questions, options and answers, in the order they are run."""
    text = json.dumps([t.model_dump(mode="json") for t in tasks], sort_keys=True)
    return hashlib.sha256(text.encode()).hexdigest()


def constant_rule(tasks: list[Task]) -> dict[Kind, str]:
    """The answer to give to every task of a kind with no reading at all: the most common answer
    of the bank for that kind (ties go to the first in alphabetical order)."""
    rule: dict[Kind, str] = {}
    for kind in KINDS:
        counts = Counter(t.answer for t in tasks if t.kind == kind)
        if counts:
            rule[kind] = min(counts, key=lambda a: (-counts[a], a))
    return rule
