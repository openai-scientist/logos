"""Run settings of the dataset engine. The Platform sends them with each run (admin API)."""

from pydantic import BaseModel, Field


class DatasetSettings(BaseModel):
    min_cell: int = Field(5, ge=1)  # a category with fewer rows shows no count
    high_missing: float = Field(0.5, gt=0, le=1)  # missing share above which a column is flagged
    max_levels: int = Field(30, ge=2)  # values listed per variable
    text_codes_max: int = Field(5, ge=0)  # text codes allowed in an otherwise numeric column
    numeric_share: float = Field(0.98, gt=0, le=1)  # share of cells that must parse
    ordinal_max_levels: int = Field(11, ge=2)  # integer columns up to this many levels are ordinal
    exploration_fraction: float = Field(0.3, gt=0, lt=1)  # rows kept for exploration
    retry_base_delay: float = Field(2.0, ge=0)  # model client backoff base, seconds
    describe_batch: int = Field(40, ge=1)  # variables described per model call
    # research questions proposed per call; the question gate holds 2–4 options (these + rewrite)
    max_questions: int = Field(3, ge=1, le=3)
    explore: bool = False  # experimental: a Data Formulator analyst explores the exploration rows
    explore_questions: int = Field(3, ge=1, le=3)  # fixed questions put to it (see steps/explore)
    explore_max_tokens: int = Field(200_000, ge=1)  # model tokens all explore calls may use
    explore_max_iterations: int = Field(4, ge=1)  # tool rounds of one analyst run
    max_unpacked_bytes: int = Field(1_500_000_000, ge=1)  # largest data file read from a zip
    discover: bool = True  # a run with no dataset searches public repositories for one
    discover_per_source: int = Field(10, ge=1)  # hits asked of each repository per search
    discover_max_shown: int = Field(8, ge=1)  # candidates the researcher sees
    discover_passes: int = Field(2, ge=1)  # searches the researcher may ask for, the first included
    discover_max_bytes: int = Field(200_000_000, ge=1)  # largest public file offered as open
    # after the data card, search public repositories for datasets that open another direction
    suggest: bool = True
