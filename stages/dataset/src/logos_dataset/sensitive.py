"""Sensitive attributes: code marks the columns that may hold one from a list of name and value
patterns, and the researcher confirms each mark. A mark the researcher denied is dropped; a mark
nobody answered stays, and the run records that it assumed so."""

from __future__ import annotations

import re
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

from logos_contract.artifacts import SensitiveMark, Variable
from logos_engine.harness import Workspace

KINDS = ("sex_gender", "ethnicity_race", "income", "health", "religion")

#: Whole words of a column name that mark a kind.
_NAME_WORDS: dict[str, frozenset[str]] = {
    "sex_gender": frozenset({"sex", "gender"}),
    "ethnicity_race": frozenset({"race", "racial", "ethnicity", "ethnic"}),
    "income": frozenset({"income", "salary", "wage", "wages", "earnings"}),
    "health": frozenset({"health", "disability", "illness", "disease", "diagnosis"}),
    "religion": frozenset({"religion", "religious", "faith", "denomination"}),
}
#: Stored values that mark a kind; a column needs two different ones.
_VALUE_WORDS: dict[str, frozenset[str]] = {
    "sex_gender": frozenset(
        {"male", "female", "man", "woman", "non-binary", "nonbinary", "transgender"}
    ),
    "ethnicity_race": frozenset(
        {"hispanic", "latino", "asian", "caucasian", "african american", "indigenous"}
    ),
    "religion": frozenset(
        {"christian", "muslim", "hindu", "buddhist", "jewish", "sikh", "atheist", "agnostic"}
    ),
}
_WORD = re.compile(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+|\d+")


def _words(name: str) -> set[str]:
    return {w.lower() for w in _WORD.findall(name)}


def _values(variable: Variable) -> set[str]:
    return {x.strip().lower() for v in variable.values for x in (v.value, v.label or "")}


def kind_of(variable: Variable) -> str | None:
    """The kind of sensitive attribute the column may hold, or None. A name decides first."""
    words = _words(variable.name)
    for kind in KINDS:
        if words & _NAME_WORDS[kind]:
            return kind
    stored = _values(variable)
    for kind, listed in _VALUE_WORDS.items():
        if len(stored & listed) >= 2:
            return kind
    return None


def code_marks(variables: list[Variable]) -> dict[str, str]:
    """Column name to kind, for every column code marks."""
    return {v.name: k for v in variables if (k := kind_of(v)) is not None}


def answers_of(ws: Workspace) -> dict[str, bool]:
    """What the researcher said for each marked column: True is sensitive, False is not."""
    return dict((ws.get("sensitive") or {}).get("answers", {}))


def standing_marks(ws: Workspace) -> list[SensitiveMark]:
    """The marks that stand: code's marks without the ones the researcher denied."""
    found: dict[str, Any] = (ws.get("sensitive") or {}).get("marks", {})
    answers = answers_of(ws)
    return [
        SensitiveMark(column=column, kind=kind, confirmed=answers.get(column) is True)
        for column, kind in found.items()
        if answers.get(column) is not False
    ]


#: True while a card is built only to be shown: a view records nothing in the run.
_SHOWING: ContextVar[bool] = ContextVar("sensitive_showing", default=False)


@contextmanager
def showing() -> Iterator[None]:
    """Build a card to show it, without recording the assumptions of its unanswered marks."""
    token = _SHOWING.set(True)
    try:
        yield
    finally:
        _SHOWING.reset(token)


def marks_of(ws: Workspace) -> list[SensitiveMark]:
    """The marks that stand, for the card. Each unanswered mark is recorded as an assumption, so
    the card shows it as the default and not as confirmed; a card built only to be shown
    (``showing``) records none."""
    answers = answers_of(ws)
    marks = standing_marks(ws)
    for mark in marks:
        if mark.column not in answers and not _SHOWING.get():
            ws.ctx.assume(
                f"Does {mark.column} hold a sensitive attribute ({mark.kind.replace('_', ' ')})?",
                ["yes", "no"],
                "yes",
                "the researcher has not answered; the code's mark stays",
            )
    return marks
