"""The shapes of a run's stage stories, as a page lays them out."""

from typing import Any, Literal

from pydantic import BaseModel, Field


class StoryFigureView(BaseModel):
    number: int
    id: str
    chart: str = Field(description="The chart kind; empty on a story saved before rows were kept.")
    caption: str
    shows: str = Field(description="The assistant's words on what it shows, when it chose it.")
    matters: str
    rows_label: str
    unit: str
    source_ids: list[str]
    item_id: str = Field(description="The id of the figure; each mark's id begins with it.")
    rows: list[dict[str, Any]]
    references: list[dict[str, Any]] = Field(
        description="The lines the stage states the marks are read against, with their source."
    )
    spec: dict[str, Any] | None = Field(
        description="The complete Vega-Lite v5 specification: draw it as it is, compute nothing."
    )
    files: dict[str, str] = Field(description="The file name of each format the figure has.")
    not_drawn: str | None = Field(description="Why the figure has no drawing.")


class StoryTableView(BaseModel):
    id: str
    caption: str
    columns: list[str]
    rows: list[list[float | int | str | bool | None]]
    rows_label: str
    source_ids: list[str]
    csv: str


class StoryCodeView(BaseModel):
    id: str
    caption: str
    filename: str
    language: str
    code: str
    reproduces: str


class StoryLimitView(BaseModel):
    kind: str
    text: str


class StoryDecisionView(BaseModel):
    what: str
    by: str
    outcome: str
    proposal: str
    chosen: str
    typed: str
    reason: str
    confirmed: bool = Field(description="True only when a researcher answered or acted.")


class StoryEvidenceView(BaseModel):
    item: str
    record_ids: list[str]


class StoryStepView(BaseModel):
    key: str
    title: str
    figures: list[StoryFigureView]
    tables: list[StoryTableView]
    code: list[StoryCodeView]
    limitations: list[StoryLimitView]
    decisions: list[StoryDecisionView]
    evidence: list[StoryEvidenceView]


class NotDrawnFigure(BaseModel):
    number: int
    caption: str
    reason: str


class StageStoryView(BaseModel):
    stage: str
    title: str
    label: str | None = Field(description="Set when the run's results are exploratory.")
    choice: Literal["assistant", "none"]
    choice_note: str
    steps: list[StoryStepView]
    not_drawn: list[NotDrawnFigure]


class StoryStepSummary(BaseModel):
    key: str
    title: str
    figures: int
    tables: int
    code: int
    limitations: int
    decisions: int


class StoryStageSummary(BaseModel):
    stage: str
    title: str
    label: str | None
    choice: Literal["assistant", "none"]
    steps: list[StoryStepSummary]


class RunStories(BaseModel):
    stages: list[StoryStageSummary]
