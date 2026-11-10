"""Run settings of the dataset engine. The Platform sends them with each run (admin API)."""

from typing import Self

from pydantic import BaseModel, Field, model_validator


class DatasetSettings(BaseModel):
    min_cell: int = Field(5, ge=1)  # a category with fewer rows shows no count
    high_missing: float = Field(0.5, gt=0, le=1)  # missing share above which a column is flagged
    max_levels: int = Field(30, ge=2)  # values listed per variable
    text_codes_max: int = Field(5, ge=0)  # text codes allowed in an otherwise numeric column
    numeric_share: float = Field(0.98, gt=0, le=1)  # share of cells that must parse
    ordinal_max_levels: int = Field(11, ge=2)  # integer columns up to this many levels are ordinal
    exploration_fraction: float = Field(0.3, gt=0, lt=1)  # rows kept for exploration
    # rows kept as a reserve when the confirmation part stays large enough (split decision);
    # calibrated 2026-11-05 on 200 planted and 200 null simulated tables: main effect power 200/200,
    # planted candidate confirmed 191/200, G1 10/200
    reserve_fraction: float = Field(0.15, ge=0, lt=1)
    # complete rows below this leave no split: the confirmation part would be a limitation
    split_min_rows: int = Field(200, ge=1)
    # a split by unit gives every part at least this many units (a few units give standard errors
    # that cannot be trusted); with fewer units the table is not split
    split_min_units: int = Field(30, ge=2)
    split_effect_size: float = Field(0.2, gt=0)  # standardised effect the confirmation part detects
    split_alpha: float = Field(0.05, gt=0, lt=1)  # two-sided level of that power calculation
    split_power: float = Field(0.8, gt=0, lt=1)  # power of that calculation
    # a column is structured-missing when its missing share reaches the first value in one level
    # of another column and the second value or less in another level
    missing_pattern_high: float = Field(0.8, gt=0, le=1)
    missing_pattern_low: float = Field(0.2, ge=0, lt=1)
    # a pair of numeric columns with one unit is a consistency candidate when the rarer order holds
    # for more than none and at most this share of the rows where both are present
    order_violation_max: float = Field(0.15, gt=0, lt=0.5)
    # numeric columns compared for near-copies and for a unit that changes between groups of rows;
    # with more, the first ones in file order are compared and the data card records the limit
    numeric_compare_max: int = Field(200, ge=2)
    # share of the filled values of a categorical column that a written value cut may set to
    # missing; a rule that cuts more is a wrong rule, and the cut is refused
    cut_share_max: float = Field(0.05, gt=0, le=1)
    # the same limit for a numeric column that is not a key; larger because a numeric column
    # holds real impossible values more often. A starting value until calibrated
    numeric_cut_share_max: float = Field(0.25, gt=0, le=1)
    # share of identical rows above which the table gets a duplicate_rows anomaly
    duplicate_share_max: float = Field(0.01, ge=0, lt=1)
    # a numeric column has extreme values when one lies this many robust spreads from its median
    # (outlier_distance) or when its quartile skewness reaches skew_max (0 to 1)
    outlier_distance: float = Field(10.0, gt=0)
    skew_max: float = Field(0.5, gt=0, le=1)
    # association with the outcome from which a column is flagged as a leakage suspect
    leakage_threshold: float = Field(0.95, gt=0, le=1)
    # least share of a primary column's levels a validation column must also have
    harmonise_min_overlap: float = Field(0.5, ge=0, le=1)
    retry_base_delay: float = Field(2.0, ge=0)  # model client backoff base, seconds
    describe_batch: int = Field(40, ge=1)  # variables described per model call
    # research questions proposed per call; the question gate holds 2–4 options (these + rewrite)
    max_questions: int = Field(3, ge=1, le=3)
    max_unpacked_bytes: int = Field(1_500_000_000, ge=1)  # largest data file read from a zip
    # a local runner may take this long to answer a job; the job then counts as failed
    local_job_timeout_seconds: int = Field(1800, ge=1)
    # the run may search public repositories: for a dataset when it has none, for the gaps of its
    # question map, and for a probability sample beside a self-selected one
    discover: bool = True
    discover_per_source: int = Field(10, ge=1)  # hits asked of each repository per search
    discover_max_shown: int = Field(8, ge=1)  # candidates kept per search
    discover_passes: int = Field(2, ge=1)  # searches per reason in one run
    # largest public file offered as open and imported without an upload
    discover_max_bytes: int = Field(200_000_000, ge=1)

    @model_validator(mode="after")
    def _parts_fit(self) -> Self:
        if self.exploration_fraction + self.reserve_fraction >= 1:
            raise ValueError("exploration_fraction and reserve_fraction must leave rows to confirm")
        return self
