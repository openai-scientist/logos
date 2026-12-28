"""The research case: the one source of a run's aim, scope and limits.

The researcher writes the case when the run is created. The PI adds its reading of the case in
``charter``; it has no field that repeats the researcher's part, so it cannot overwrite it. Every
stage receives the case in ``inputs.params.case``. A settled case does not change for the rest
of the run.
"""

import re
from datetime import datetime
from enum import StrEnum
from typing import Any, Literal, Self

from pydantic import Field, ValidationError, model_validator

from .base import ContractModel

TEXT_MIN = 12
TEXT_MAX = 2000
CONTEXT_MAX = 4000
ITEM_MAX = 500
MAX_CONSTRAINTS = 20
MAX_REFERENCES = 30
MAX_DOMAINS = 10
MAX_OPEN_QUESTIONS = 5
MAX_CLARIFICATIONS = 10

_DOI = re.compile(r"\b(10\.\d{4,9}/[^\s\"<>]+)", re.IGNORECASE)


class ResearchProfile(ContractModel):
    domain: str | None = None
    research_type: str | None = None


class IntentKind(StrEnum):
    #: Check a claim the researcher already holds.
    test = "test"
    #: Compare methods, conditions or groups.
    compare = "compare"
    #: Find what explains an outcome.
    explain = "explain"
    #: Find which questions a dataset can answer; the problem comes from the dataset stage.
    explore_dataset = "explore_dataset"


class Intent(ContractModel):
    kind: IntentKind
    #: What the researcher will do with the result.
    text: str = Field(min_length=TEXT_MIN, max_length=TEXT_MAX)


class Problem(ContractModel):
    text: str = Field(min_length=TEXT_MIN, max_length=TEXT_MAX)
    #: researcher: typed by the researcher (also when refined at the dataset gate);
    #: dataset_proposed: a question the dataset stage proposed and that was chosen;
    #: hypothesis_proposed: a question the hypothesis stage formed and pinned in its set.
    source: Literal["researcher", "dataset_proposed", "hypothesis_proposed"] = "researcher"
    #: The researcher's submission before an approved refinement.
    original_text: str | None = Field(default=None, exclude_if=lambda value: value is None)


class Reference(ContractModel):
    #: A DOI, a URL or a title.
    citation: str = Field(min_length=3, max_length=ITEM_MAX)
    note: str = Field("", max_length=ITEM_MAX)
    #: ``literature``: a source the question builds on; ``data``: the record of the dataset the run
    #: analyses, which Writing cites and the literature stages do not screen.
    role: Literal["literature", "data"] = "literature"
    #: Who stands behind the reference. ``agent``: a data reference the agent proposed from a
    #: catalogue search that the researcher has not confirmed; ``researcher``: they confirmed it;
    #: None: not stated (every reference before this field).
    by: Literal["researcher", "agent"] | None = None

    @property
    def doi(self) -> str | None:
        """The DOI in the citation, lower case and without trailing punctuation; None if absent."""
        match = _DOI.search(self.citation)
        return match[1].rstrip(".,;)").lower() if match else None


class Charter(ContractModel):
    """`pi.charter/v1`: the PI's reading of the case, fixed before results exist, in the spirit
    of a pre-registration. No field repeats the researcher's part of the case."""

    objectives: list[str] = Field(min_length=1)
    scope_in: list[str] = Field(default_factory=list)
    scope_out: list[str] = Field(default_factory=list)
    success_criteria: list[str] = Field(min_length=1)
    kill_criteria: list[str] = Field(default_factory=list)
    risk_posture: Literal["exploratory", "confirmatory"] = "exploratory"
    #: What the PI inferred because the case did not say it.
    assumptions: list[str] = Field(default_factory=list)
    #: Questions only the researcher can answer (light mode). Their answers become
    #: ``case.clarifications``; in auto mode the PI writes assumptions instead and asks nothing.
    open_questions: list[str] = Field(default_factory=list, max_length=MAX_OPEN_QUESTIONS)
    #: ``domain`` comes from ``case.domains`` (set by the Platform); the PI picks ``research_type``.
    profile: ResearchProfile = Field(default_factory=ResearchProfile)


class Clarification(ContractModel):
    """A PI question and the researcher's answer: part of the researcher's side of the case."""

    question: str = Field(min_length=1, max_length=ITEM_MAX)
    answer: str = Field(min_length=1, max_length=TEXT_MAX)


class Amendment(ContractModel):
    """A change the researcher made to a settled case, disclosed like a deviation from a
    pre-registration. Stages started before ``version`` ran on the earlier case."""

    version: int = Field(ge=2)
    fields: list[str] = Field(min_length=1)
    reason: str = Field(min_length=TEXT_MIN, max_length=TEXT_MAX)
    at: datetime


class CaseDataset(ContractModel):
    """The dataset snapshot a case is bound to."""

    dataset_version_id: str
    snapshot_sha256: str
    card_sha256: str
    #: Where the rows were read from when the dataset came through a connection: the kind of the
    #: connection, when it was read (UTC, ISO 8601) and what was read. Never the text of a query.
    connection_kind: str | None = None
    fetched_at: str | None = None
    selection: Literal["table", "query", "timeseries"] | None = None


class ResearchCase(ContractModel):
    version: int = Field(1, ge=1)
    status: Literal["draft", "settled"] = "draft"
    intent: Intent
    problem: Problem | None = None
    context: str = Field("", max_length=CONTEXT_MAX)
    constraints: list[str] = Field(default_factory=list, max_length=MAX_CONSTRAINTS)
    references: list[Reference] = Field(default_factory=list, max_length=MAX_REFERENCES)
    domains: list[str] = Field(default_factory=list, max_length=MAX_DOMAINS)
    dataset_version_id: str | None = None
    dataset: CaseDataset | None = None
    #: The researcher's answers to the PI's open questions.
    clarifications: list[Clarification] = Field(default_factory=list, max_length=MAX_CLARIFICATIONS)
    #: Changes after the case settled, oldest first.
    amendments: list[Amendment] = Field(default_factory=list)
    #: The PI's reading of the case; None while no charter is settled or when the PI is off.
    charter: Charter | None = None

    @model_validator(mode="after")
    def validate_case(self) -> Self:
        exploring = self.intent.kind == IntentKind.explore_dataset
        if exploring and self.dataset_version_id is None:
            raise ValueError("intent explore_dataset requires a dataset")
        if self.problem is None and not exploring:
            raise ValueError("the problem is required unless the intent is explore_dataset")
        if any(len(item) > ITEM_MAX or not item.strip() for item in self.constraints):
            raise ValueError(f"each constraint has 1..{ITEM_MAX} characters")
        return self

    def gaps(self) -> list[str]:
        """Optional parts the researcher left empty; each makes the case weaker, none blocks it."""
        empty = {
            "context": not self.context.strip(),
            "constraints": not self.constraints,
            "references": not self.references,
            "domains": not self.domains,
        }
        return [name for name, missing in empty.items() if missing]

    @classmethod
    def from_params(cls, params: dict[str, Any], *, settled: bool = True) -> "ResearchCase":
        """The case an engine received. Raises ValueError when it is missing, invalid, or (with
        ``settled``) still a draft."""
        raw = params.get("case")
        if not isinstance(raw, dict):
            raise ValueError("inputs.params.case is missing")
        try:
            case = cls.model_validate(raw)
        except ValidationError as exc:
            error = exc.errors()[0]
            where = ".".join(["inputs.params.case", *(str(part) for part in error["loc"])])
            raise ValueError(f"{where} is invalid: {error['msg']}") from None
        if settled and case.status != "settled":
            raise ValueError("inputs.params.case is not settled")
        return case
