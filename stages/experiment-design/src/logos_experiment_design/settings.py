"""Run settings of the experiment design engine. The Platform sends them with each run."""

from typing import Literal

from pydantic import BaseModel, Field


class ExperimentDesignSettings(BaseModel):
    alpha: float = Field(0.05, gt=0, lt=1)  # level of every test of the plan
    min_power: float = Field(0.8, gt=0, lt=1)  # below it a hypothesis is labelled exploratory
    power_reps: int = Field(200, ge=1)  # fresh twins run to measure power, bias and coverage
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
    twin_sd_max: float = Field(
        0.25, gt=0
    )  # largest relative gap of a twin column's spread from the release; above it: exploratory
    power_mcse_factor: float = Field(
        2.0, ge=0
    )  # Monte Carlo errors by which power must clear min_power for the label confirmatory, and by
    # which a bias must pass bias_tolerance to count against the plan
    tail_ratio_limit: float = Field(
        6.0, gt=0
    )  # 1st-to-99th percentile range over the interquartile range above which a plan records a
    # choice about the tails; a normal variable gives 3.45, a lognormal of sigma 1 about 7
    min_main_figures: int = Field(3, ge=1)  # main figure slots the plan names before the lock
    max_levels: int = Field(30, ge=2)  # levels of a categorical column a release shows
    min_cell: int = Field(5, ge=1)  # a count below it is never released
    covariate_alpha: float = Field(
        0.05, gt=0, lt=1
    )  # a column related to the exposure (p value below this) is a known cause in the checks
    covariate_filled_min: float = Field(
        0.5, gt=0, le=1
    )  # least share of the rows a default covariate must fill in
    collinearity_vif: float = Field(
        10.0, gt=1
    )  # a covariate set whose variance inflation factor is above it is listed in the plan and
    # raises a signal; not settled by simulation 2026-11-05: a false supported claim on 8 of the 200
    # null tables and recall 800/800 at 5, 10 and 20 alike, because no verdict depends on it, so the
    # starting value stays
    max_questions: int = Field(
        5, ge=0
    )  # most columns the timing question lists besides those a verdict can flip on; the rest keep
    # the code default
    margin_tolerance: float = Field(
        0.25, ge=0
    )  # relative gap of the researcher's margin from the agent's above which the plan lists it
    rehearsal_permutations: int = Field(
        20, ge=1
    )  # runs of the planned analysis on a twin with the exposure scrambled, before the model
    # form is chosen; a starting value until calibration
    table_job_timeout_seconds: int = Field(1800, ge=1)  # the data host may take this long to answer
    implication_level: float = Field(
        0.05, gt=0, lt=1
    )  # level of a test of what a stated role implies on the exploration rows, Holm over anchors
    implication_power: float = Field(
        0.8, gt=0, lt=1
    )  # power a test needs against the relation a role implies before a miss counts against it
    branch_sparse_rows: int = Field(
        10, ge=1
    )  # a level of the exposure or of a categorical covariate with fewer rows than this is sparse
    # and the plan merges it by the rule it states; a starting value until calibration
    branch_row_tolerance: float = Field(
        0.2, ge=0
    )  # share by which the analysed rows may differ from the planned rows before the plan reruns
    # its power at those rows; a starting value until calibration
    branch_missing_share: float = Field(
        0.2, ge=0, le=1
    )  # share of incomplete rows above which the plan names its missing-data branch, which is
    # deferred; a starting value until calibration
    question_checks: bool = True  # check each question of a tool against the frame of a question
    # and put it through the question queue before the researcher sees it; off asks it directly
    mode: Literal["repair", "workbench"] = "repair"  # repair: the agent writes the plan item by
    # item and every red item blocks the lock; workbench: code builds a valid design and a first
    # answer at once, and only a failed check of that design blocks the lock
