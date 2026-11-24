"""The story of a stage: every fact, decision, limitation and figure of the stage in one checked
place, built by code from the objects the stage already holds.

A number never sits in a sentence. A fact has a key; a sentence names it with a ``{{key}}`` mark
that a reader or the writer prints from the fact. A sentence that carries a digit outside a mark,
or a mark that names no fact, is refused when the story is built."""

import re
from enum import StrEnum
from typing import Any, Self

from pydantic import Field, model_validator

from logos_contract.base import STAGE_STORY, ContractModel

__all__ = [
    "STAGE_STORY",
    "StageStory",
    "StoryDecision",
    "StoryFact",
    "StoryFigure",
    "StoryLimitation",
    "Validity",
    "marks_of",
]

#: A mark in a sentence. The key is a name of letters, digits and ``_ . : -``.
MARK = re.compile(r"\{\{([A-Za-z0-9_.:-]+)\}\}")


def marks_of(text: str) -> list[str]:
    """The fact keys a sentence names, in order."""
    return MARK.findall(text)


def _check_text(text: str, keys: set[str], where: str) -> None:
    for key in marks_of(text):
        if key not in keys:
            raise ValueError(f"{where}: the mark {{{{{key}}}}} names no fact")
    if any(ch.isdigit() for ch in MARK.sub("", text)):
        raise ValueError(f"{where}: a digit stands outside a mark; put the number in a fact")


class Validity(StrEnum):
    """The four kinds of validity of Shadish, Cook and Campbell (2002)."""

    internal = "internal"
    external = "external"
    construct = "construct"
    statistical_conclusion = "statistical_conclusion"


class StoryFact(ContractModel):
    key: str = Field(pattern=r"^[A-Za-z0-9_.:-]+$")
    #: The value after the stage's own disclosure rules; None when a small count is withheld.
    value: float | int | str | bool | None = None
    unit: str = ""
    #: Decimal places of a number; None for a count, a word or a withheld value.
    precision: int | None = Field(default=None, ge=0)
    #: The id of the record that holds the fact.
    source: str = Field(min_length=1)


class StoryDecision(ContractModel):
    """One line of the stage's decision log."""

    action: str = Field(min_length=1)
    actor: str
    level: str
    outcome: str
    reason: str = ""
    proposal: str = ""
    options: list[str] = Field(default_factory=list)
    chosen: str = ""
    typed: str = ""
    affected: list[str] = Field(default_factory=list)
    #: True only when a researcher answered or acted. An auto-mode default, a rule of code and an
    #: agent's own call are never confirmed.
    confirmed: bool = False


class StoryLimitation(ContractModel):
    kind: Validity
    text: str = Field(min_length=1)
    source: str = Field(min_length=1)


class StoryFigure(ContractModel):
    kind: str = Field(min_length=1)
    #: The aggregate data the stage prepares for the figure.
    data: dict[str, Any] = Field(default_factory=dict)
    caption: str = Field(min_length=1)


class StageStory(ContractModel):
    stage: str = Field(min_length=1)
    facts: list[StoryFact] = Field(default_factory=list)
    decisions: list[StoryDecision] = Field(default_factory=list)
    limitations: list[StoryLimitation] = Field(default_factory=list)
    figures: list[StoryFigure] = Field(default_factory=list)

    @model_validator(mode="after")
    def _text_names_facts(self) -> Self:
        keys = [f.key for f in self.facts]
        if len(set(keys)) != len(keys):
            raise ValueError("fact keys must be unique")
        known = set(keys)
        for i, limitation in enumerate(self.limitations):
            _check_text(limitation.text, known, f"limitations[{i}]")
        for i, figure in enumerate(self.figures):
            _check_text(figure.caption, known, f"figures[{i}].caption")
        return self
