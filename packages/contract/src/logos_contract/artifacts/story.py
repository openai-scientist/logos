"""The story of a stage: every fact, decision, limitation, figure, table, code file and evidence
link of the stage in one checked place, built by code from the objects the stage already holds.

A number never sits in a sentence. A fact has a key; a sentence names it with a ``{{key}}`` mark
that a reader or the writer prints from the fact. A sentence that carries a digit outside a mark,
or a mark that names no fact, is refused when the story is built. Each sentence also carries its
filled form (``shown``), so no reader meets a mark. Rows of figures and tables are computed by
code and hold numbers as values, never as sentences."""

import re
from collections.abc import Mapping
from enum import StrEnum
from typing import Any, Literal, Self

from pydantic import Field, model_validator

from logos_contract.base import STAGE_STORY, ContractModel

__all__ = [
    "CHART_KINDS",
    "STAGE_STORY",
    "StageStory",
    "StoryCode",
    "StoryDecision",
    "StoryEvidence",
    "StoryFact",
    "StoryFigure",
    "StoryLimitation",
    "StoryStep",
    "StoryTable",
    "Validity",
    "fill_story_marks",
    "marks_of",
]

#: A mark in a sentence. The key is a name of letters, digits and ``_ . : -``.
MARK = re.compile(r"\{\{([A-Za-z0-9_.:-]+)\}\}")

#: The chart kinds a figure can be drawn as; ``rows`` holds what the kind reads.
CHART_KINDS = (
    "bar",
    "distribution",
    "interval",
    "curve",
    "scatter",
    "heatmap",
    "flow",
    "tree",
    "diagram",
    "table",
)
RowsLabel = Literal["", "exploration", "confirmation"]


def _unset(value: Any) -> bool:
    """A field added later is left out when empty, so a story saved before keeps its hash."""
    return not value


def marks_of(text: str) -> list[str]:
    """The fact keys a sentence names, in order."""
    return MARK.findall(text)


def fill_story_marks(text: str, facts: Mapping[str, "StoryFact"]) -> str:
    """``text`` with each mark replaced by the value of its fact; a withheld value reads
    "withheld"."""

    def value(match: re.Match[str]) -> str:
        fact = facts[match.group(1)]
        if fact.value is None:
            return "withheld"
        if isinstance(fact.value, bool):
            return "yes" if fact.value else "no"
        if isinstance(fact.value, float) and fact.precision is not None:
            return f"{fact.value:.{fact.precision}f}"
        return f"{fact.value:g}" if isinstance(fact.value, float) else str(fact.value)

    return MARK.sub(value, text)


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


class StoryStep(ContractModel):
    key: str = Field(pattern=r"^[a-z0-9_-]+$")
    title: str = Field(min_length=1)


class StoryFact(ContractModel):
    key: str = Field(pattern=r"^[A-Za-z0-9_.:-]+$")
    #: The value after the stage's own disclosure rules; None when a small count is withheld.
    value: float | int | str | bool | None = None
    unit: str = ""
    #: Decimal places of a number; None for a count, a word or a withheld value.
    precision: int | None = Field(default=None, ge=0)
    #: The id of the record that holds the fact.
    source: str = Field(min_length=1)
    step: str = Field(default="", exclude_if=_unset)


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
    step: str = Field(default="", exclude_if=_unset)


class StoryLimitation(ContractModel):
    kind: Validity
    text: str = Field(min_length=1)
    source: str = Field(min_length=1)
    step: str = Field(default="", exclude_if=_unset)
    shown: str = Field(default="", exclude_if=_unset)


class StoryFigure(ContractModel):
    kind: str = Field(min_length=1)
    #: The aggregate data the stage prepares for the figure.
    data: dict[str, Any] = Field(default_factory=dict)
    caption: str = Field(min_length=1)
    step: str = Field(default="", exclude_if=_unset)
    id: str = Field(default="", exclude_if=_unset)
    #: How the figure is drawn, one of ``CHART_KINDS``, and the rows that kind reads.
    chart: str = Field(default="", exclude_if=_unset)
    rows: list[dict[str, Any]] = Field(default_factory=list, exclude_if=_unset)
    unit: str = Field(default="", exclude_if=_unset)
    rows_label: RowsLabel = Field(default="", exclude_if=_unset)
    source_ids: list[str] = Field(default_factory=list, exclude_if=_unset)
    shown: str = Field(default="", exclude_if=_unset)
    #: The lines a reader compares the marks with, as the stage states them, each
    #: ``{axis: "x" | "y", value, label, source}``; ``to`` makes it a band from ``value``.
    references: list[dict[str, Any]] = Field(default_factory=list, exclude_if=_unset)
    #: The agent's words on what the figure shows and why it matters, when the agent chose it.
    shows: str = Field(default="", exclude_if=_unset)
    matters: str = Field(default="", exclude_if=_unset)


class StoryTable(ContractModel):
    """Rows computed by code. A cell is a value, never a sentence with a number in it."""

    step: str = ""
    id: str = Field(min_length=1)
    caption: str = Field(min_length=1)
    columns: list[str] = Field(min_length=1)
    rows: list[list[float | int | str | bool | None]] = Field(default_factory=list)
    rows_label: RowsLabel = ""
    source_ids: list[str] = Field(default_factory=list)
    shown: str = ""

    @model_validator(mode="after")
    def _rows_fit(self) -> Self:
        if any(len(row) != len(self.columns) for row in self.rows):
            raise ValueError(f"table {self.id}: a row does not fit its columns")
        return self


class StoryCode(ContractModel):
    """A runnable file and what it reproduces."""

    step: str = ""
    id: str = Field(min_length=1)
    caption: str = Field(min_length=1)
    filename: str = Field(min_length=1)
    language: str = "python"
    code: str = Field(min_length=1)
    reproduces: str = Field(min_length=1)
    shown: str = ""


class StoryEvidence(ContractModel):
    """The records an item of the story rests on."""

    step: str = ""
    item: str = Field(min_length=1)
    record_ids: list[str] = Field(min_length=1)


class StageStory(ContractModel):
    stage: str = Field(min_length=1)
    facts: list[StoryFact] = Field(default_factory=list)
    decisions: list[StoryDecision] = Field(default_factory=list)
    limitations: list[StoryLimitation] = Field(default_factory=list)
    figures: list[StoryFigure] = Field(default_factory=list)
    steps: list[StoryStep] = Field(default_factory=list, exclude_if=_unset)
    tables: list[StoryTable] = Field(default_factory=list, exclude_if=_unset)
    code: list[StoryCode] = Field(default_factory=list, exclude_if=_unset)
    evidence: list[StoryEvidence] = Field(default_factory=list, exclude_if=_unset)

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
            for words in (figure.shows, figure.matters):
                _check_text(words, known, f"figures[{i}]")
        for name in ("tables", "code"):
            for i, item in enumerate(getattr(self, name)):
                _check_text(item.caption, known, f"{name}[{i}].caption")
        ids = [item.id for item in [*self.figures, *self.tables, *self.code] if item.id]
        if len(set(ids)) != len(ids):
            raise ValueError("ids of figures, tables and code must be unique")
        return self
