"""The shapes of the experiment result package, as a page lays out its two levels."""

from typing import Any, Literal

from pydantic import BaseModel, Field

from management.research.schemas.stories import StageStoryView, StoryFigureView

SectionState = Literal["present", "stale", "under_reassessment", "missing"]


class ErpSectionView(BaseModel):
    key: str
    title: str
    state: SectionState
    state_words: str
    reason: str = Field(description="Why the section is not current; empty when it is.")
    version: int = Field(description="0 when no version was ever handed over.")
    sha256: str | None
    change_note: str = Field(description="What changed from the version before this one.")
    deviation: str = Field(description="Set when an upstream change reached the locked protocol.")


class KeyNumber(BaseModel):
    text: str = Field(description="The number as it is read: unit, interval and rows.")
    value: float | None
    unit: str
    low: float | None
    high: float | None
    rows: int | None
    rows_label: Literal["exploration", "confirmation"]


class CardStates(BaseModel):
    execution: str
    computation: str
    verdict: str
    claim: str


class CardCodes(BaseModel):
    execution_status: str | None
    verdict: str | None
    claim: str | None


class AnswerCard(BaseModel):
    item_id: str
    hypothesis_id: str
    label: str | None = Field(description="Set when the run's results are exploratory.")
    codes: CardCodes
    statement: str
    key_number: KeyNumber | None
    means: str
    notable: list[str]
    states: CardStates
    why: list[str]
    limits: list[str]
    next: str


class EstimatesTable(BaseModel):
    columns: list[str]
    rows: list[list[float | int | str | bool | None]]


class ErpOverview(BaseModel):
    title: str
    language: str
    label: str | None
    version: int
    supersedes_version: int | None
    change_notes: list[str]
    status: Literal["complete", "partial"]
    status_words: str
    sections: list[ErpSectionView]
    answers: list[AnswerCard]
    figures_note: str
    key_figures: list[StoryFigureView]
    estimates: EstimatesTable
    limits: list[str] = Field(description="The limits that change a claim.")
    next_work: list[str]


class ReproducibilityKind(BaseModel):
    kind: Literal["analysis", "presentation", "independent_verification"]
    title: str
    needs: list[str]
    proves: str
    available: bool
    missing: str = Field(description="Why it cannot be done yet.")
    files: list[str] = Field(description="The paths of its files in the export.")


class ErpData(BaseModel):
    intelligence: dict[str, Any]
    provenance: dict[str, Any]


class ErpMethodology(BaseModel):
    protocol: dict[str, Any]
    design: dict[str, Any]


class ErpLimitation(BaseModel):
    text: str
    stage: str


class ErpDecision(BaseModel):
    stage: str
    by: str
    what: str
    choice: str
    reason: str


class ErpAppendix(BaseModel):
    sections: list[ErpSectionView]
    change_notes: list[str]
    hypotheses: list[str]


class ErpFull(BaseModel):
    scientific_foundation: dict[str, Any]
    data: ErpData
    methodology: ErpMethodology
    stages: list[StageStoryView] = Field(
        description="Every step of every stage, with all figures, tables and code."
    )
    limitations: list[ErpLimitation]
    decisions: list[ErpDecision]
    implications: list[str]
    references: list[dict[str, Any]]
    reproducibility: list[ReproducibilityKind]
    appendix: ErpAppendix
