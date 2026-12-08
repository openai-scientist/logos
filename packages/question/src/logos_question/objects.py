"""The objects of the question core, kept in the same study record as the data core's.

Each is a ``Stored`` of the data core: an identifier from its content, a version and the objects it
is based on. A new version of a question is a new entry based on the one before; nothing is
rewritten. The kinds are registered in the data core's ``KINDS`` at import, so one record reads
the objects of both cores.
"""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from logos_data.objects import KINDS, Stored
from logos_question.families import Claim, Family

#: Who wrote the question's words: the researcher, the researcher editing a proposal, or the
#: researcher keeping a proposal as it was.
QuestionSource = Literal["researcher", "researcher_edited", "proposal_kept"]
#: Whether a hypothesis was stated before its columns were looked at, or after.
Look = Literal["before", "after"]


class Question(Stored):
    """A question of the study: what it asks, why it matters, what answers it and how far its
    answer may go. ``targets`` names the columns by role (``families.REQUIRED_ROLES``); a question
    without data names none. ``ceiling`` is the one code computed, never one an agent sets."""

    text: str = Field(min_length=1)
    source: QuestionSource
    why_it_matters: str = ""
    kind: str = Field(min_length=1)
    family: Family
    unit: str = ""
    population: str = ""
    targets: dict[str, list[str]] = {}
    done_when: str = ""
    ceiling: Claim
    ceiling_reasons: list[str] = []
    threats: list[str] = []
    rivals: list[str] = []
    measurement_validity: dict[str, str] = {}
    main: bool = False
    proposed_by: str
    chosen_by: str | None = None


class Hypothesis(Stored):
    """An answer the question expects, with how it could be refuted. ``look`` is computed from the
    look ledger, never declared: ``after`` names the looks of its columns in ``looked``."""

    question: str = Field(min_length=1)
    form: str = Field(min_length=1)
    reasoning: list[str] = []
    statement: str = Field(min_length=1)
    refuted_if: str = Field(min_length=1)
    rival: bool = False
    columns: dict[str, list[str]] = {}
    look: Look
    looked: list[str] = []
    grounds: list[str] = []
    dag_reviewed_by: str | None = None
    limits: list[str] = []
    proposed_by: str


class Decision(Stored):
    """What a person decided at a stop of the stage: which stop, what, in their words. A stop
    answered "I do not know" is a decision too; ``known`` is then False."""

    stop: str = Field(min_length=1)
    subject: str = Field(min_length=1)
    choice: str
    reason: str = ""
    known: bool = True
    by: str = Field(min_length=1)


for _cls in (Question, Hypothesis, Decision):
    KINDS.setdefault(_cls.__name__, _cls)
