"""Run settings of the experiment design engine. The Platform sends them with each run."""

from pydantic import BaseModel, Field


class ExperimentDesignSettings(BaseModel):
    alpha: float = Field(0.05, gt=0, lt=1)  # level of every test of the plan
    min_power: float = Field(0.8, gt=0, lt=1)  # below it a hypothesis is labelled exploratory
    power_reps: int = Field(200, ge=1)  # fresh twins run to measure power, bias and coverage
    min_permutations: int = Field(200, ge=1)  # permutations that measure the false-positive rate
    fpr_low: float = Field(0.02, ge=0, lt=1)  # lowest false-positive rate the diagnosis accepts
    fpr_high: float = Field(0.08, gt=0, le=1)  # highest false-positive rate the diagnosis accepts
    coverage_min: float = Field(
        0.85, ge=0, le=1
    )  # least share of intervals holding the planted effect
    bias_tolerance: float = Field(0.1, ge=0)  # largest mean bias, as a share of the planted effect
    big_factor: int = Field(10, ge=1)  # rows of the big twin that finds the planted strength
    max_rows: int = Field(200_000, ge=1)  # most rows of the big twin
    diagnosis_seconds: float = Field(600, gt=0)  # time cap of the diagnosis of one hypothesis
    golden_seed: int = 20251027  # seed of the twin whose program output is fixed as golden output
    twin_tv_max: float = Field(
        0.1, gt=0, le=1
    )  # largest marginal distance of a twin from its release
    twin_corr_max: float = Field(0.15, gt=0, le=2)  # largest rank correlation gap of a twin
    min_main_figures: int = Field(3, ge=1)  # main figure slots the plan names before the lock
    max_levels: int = Field(30, ge=2)  # levels of a categorical column a release shows
    min_cell: int = Field(5, ge=1)  # a count below it is never released
    table_job_timeout_seconds: int = Field(1800, ge=1)  # the data host may take this long to answer
