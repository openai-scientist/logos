"""What a screening check is: an id, a category, a severity and a function over one prepared table.

The shape follows OHDSI's Data Quality Dashboard: each check has a Kahn category and a threshold
given by the caller, compares a count of violations with a number of rows, and answers "not
applicable" with a reason when a table cannot be judged, so "no finding" always means "looked and
found nothing". A count between 1 and ``min_cell - 1`` leaves as None, and a share computed from
such a count leaves as the share of ``min_cell`` rows, so that the share and the row count cannot
be multiplied back into the small count."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from threading import Lock
from typing import Any, Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from logos_tables.relations import Rows

Answer = dict[str, Any]
Category = Literal["conformance", "completeness", "plausibility"]
Severity = Literal["major", "minor"]

CONFORMANCE: Category = "conformance"
COMPLETENESS: Category = "completeness"
PLAUSIBILITY: Category = "plausibility"
MAJOR: Severity = "major"
MINOR: Severity = "minor"
TOO_FEW_ROWS = "too_few_rows"
NO_EXPLORATION_ROWS = "no_exploration_rows"  # the split leaves no row for a check to read
NO_OUTCOME = "no_outcome_named"  # a check that relates columns to an outcome has none to read
NOT_READ = "not_read"  # a column the check is not given the values of, or cannot read
CHECK_FAILED = "check_failed"  # the check raised; its message may quote a cell, so it stays here
NOT_FINITE = "not_finite"  # the number a finding rests on is not a finite number
DECIMALS = 6
#: Counts of patterns, levels or units: they say nothing about how few rows share a value.
NOT_ROWS = frozenset({"n_patterns", "n_levels", "n_sparse", "n_units"})


class PositivityPair(BaseModel):
    exposure: str
    covariates: list[str]


class ScreeningArgs(BaseModel):
    numeric: list[str]  # columns the profile reads as numbers
    missing_codes: dict[str, list[str]] = {}  # declared missing codes per column: no value
    outcomes: list[str] = []  # their values are read only by a check that declares it
    # for an outcome, the columns that measure the same thing earlier: a 0 of the outcome beside a
    # positive value of one of them may be a missing value
    earlier: dict[str, list[str]] = {}
    # when set, every check that reads the values of a column reads only these rows: the
    # exploration part of the split, so the rows that confirm never shape a finding; a check that
    # reads only which cells are empty still counts them on every row
    rows: Rows | None = None
    identifiers: list[str] = []  # columns that name a row or a unit and are no measurement
    # columns whose values hold several answers or free text: their values name no group of rows
    not_groups: list[str] = []
    # columns someone stated group rows (units sharing a context): the only candidates of the
    # cluster check
    groupings: list[str] = []
    min_cell: int = Field(ge=1)
    threads: int = Field(1, ge=1)  # checks that run side by side; the findings do not depend on it
    max_levels: int = Field(ge=2)  # most levels of a column read as categories
    max_columns: int = Field(ge=2)  # most columns of a check whose cost grows with their square
    missing_share_max: float = Field(ge=0, le=1)  # share of a column missing that is reported
    leakage_association: float = Field(gt=0, le=1)  # association with an outcome that is reported
    # association with an outcome from which a column is named as of unknown order, below the level
    # of leakage_association
    order_unconfirmed_association: float = Field(gt=0, le=1)
    missing_pattern_share: float = Field(gt=0, le=1)  # share of the rows in one pattern reported
    co_missing_jaccard: float = Field(gt=0, le=1)  # overlap of two missing masks that is reported
    no_value_names: list[str] = []  # columns whose values may not leave, so they never gate
    gated_open_min: float = Field(gt=0, le=1)  # filled share of the open levels of a gate
    gated_share_min: float = Field(gt=0, le=1)  # share of the rows the closed levels must hold
    # chance that a level is empty only because the column is often empty; a level above it stays
    # outside the gate
    gated_chance_max: float = Field(gt=0, lt=1)
    completers_min_effect: float = Field(gt=0, lt=1)  # correlation-scale gap between who answered
    completers_max_columns: int = Field(ge=1)  # most columns kept per outcome, strongest first
    question_columns: list[str] = []  # the columns of the question: their empty cells are split
    break_off_core_fill: float = Field(gt=0, le=1)  # answered share that makes a column core
    break_off_tail_share: float = Field(gt=0, le=1)  # empty core columns at the end, for a stop
    break_off_min_columns: int = Field(ge=2)  # fewest core columns read for stopping
    break_off_share_min: float = Field(gt=0, le=1)  # share of the rows that stop to be reported
    mcar_alpha: float = Field(gt=0, lt=1)  # p-value of Little's test below which it is reported
    little_max_columns: int = Field(ge=2)  # most numeric columns of Little's test
    missing_model_alpha: float = Field(gt=0, lt=1)  # false discovery rate of the predictor screen
    missing_model_auc: float = Field(gt=0.5, le=1)  # AUC of the model of a mask that is reported
    missing_model_max_predictors: int = Field(ge=1)  # most predictors in that model
    bounds: dict[str, tuple[float, float]] = {}  # the bounds a file or the researcher states
    ordinal_max_levels: int = Field(ge=2)  # most steps of a scale of whole numbers from 1
    zero_excess_min: float = Field(gt=0, le=1)  # zeros of a count above its fit that are reported
    zero_share_min: float = Field(gt=0, le=1)  # zeros of a column with decimals that are reported
    floor_ceiling_share: float = Field(gt=0, le=1)  # share at an end of a scale that is reported
    floor_ceiling_min_levels: int = Field(ge=3)  # fewest distinct values for that reading
    rounding_whipple: float = Field(gt=1, le=5)  # Whipple index that is reported
    rounding_min_levels: int = Field(ge=2)  # fewest distinct values for that reading
    rare_event_share: float = Field(gt=0, le=0.5)  # smaller class of two below which it is reported
    sparse_level_rows: int = Field(ge=2)  # rows below which a level is sparse
    sparse_level_thin_rows: int = Field(ge=2)  # rows below which a level's contrast is unreliable
    sparse_level_thin_even_ratio: float = Field(gt=0, le=1)  # of an even split, also needed
    sparse_level_thin_share: float = Field(gt=0, lt=1)  # share of parameters on thin levels
    mixed_type_min_share: float = Field(gt=0, le=0.5)  # rarer kind of cell reported from this share
    long_text_ratio: float = Field(gt=1)  # times the median length of a column, for a long cell
    long_text_min_chars: int = Field(ge=1)  # a cell shorter than this is never long
    cluster_min_units: int = Field(ge=2)  # fewest units of a column read as a cluster
    cluster_icc_min: float = Field(gt=0, le=1)  # intraclass correlation that is reported
    dates: list[str] = []  # columns that order the rows in time
    drift_fraction: float = Field(gt=0, le=0.5)  # share of the rows compared at each end
    drift_min_d: float = Field(gt=0, le=1)  # Kolmogorov-Smirnov distance that is reported
    drift_alpha: float = Field(gt=0, lt=1)  # p-value limit after Bonferroni
    linear_vif: float = Field(gt=1)  # variance inflation factor that is reported
    linear_max_missing: float = Field(ge=0, le=1)  # most missing share of a column read for it
    positivity: list[PositivityPair] = []  # the exposures of the question map
    positivity_bound: float = Field(
        gt=0, lt=0.5
    )  # preference for a contrast that counts as extreme
    positivity_share_max: float = Field(gt=0, le=1)  # share of extreme rows that is reported
    # rows per fitted parameter below which that model is too close to its rows to conclude
    positivity_min_rows_per_parameter: float = Field(gt=0)


@dataclass(frozen=True)
class Gate:
    """The levels of the column ``by`` at which no row has a value of one other column, and which
    rows hold them. Code sees only this absence; whether those rows were not asked is for the
    researcher to say."""

    by: str
    levels: list[str]
    closed: np.ndarray


@dataclass(frozen=True)
class Table:
    """One table prepared for the checks. ``numeric`` and ``categorical`` are the measured columns:
    no identifier and no outcome is in them."""

    frame: pd.DataFrame
    numeric: list[str]
    categorical: list[str]
    args: ScreeningArgs
    shapes: dict[str, str] = field(default_factory=dict)  # measured numeric column -> its shape
    # the cells as the file gave them, for a check that reads each column alone
    raw: pd.DataFrame = field(default_factory=pd.DataFrame)
    gates: dict[str, Gate] = field(default_factory=dict)  # column with empty cells -> its gate
    # what two checks both need of the same columns, read once: (outcome, columns) -> association
    # of each column with the outcome. The views cut from one table share it, under the lock.
    scans: dict[Any, Any] = field(default_factory=dict)
    scans_lock: Lock = field(default_factory=Lock)


@dataclass(frozen=True)
class Hit:
    """What a check found about ``columns``: raw counts, the number it rests on, and the levels of
    a column it names."""

    columns: list[str]
    counts: dict[str, int | None]
    statistic: dict[str, Any] | None = None
    levels: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class Skip:
    """Why a check could not judge ``columns``."""

    columns: list[str]
    reason: str


@dataclass(frozen=True)
class Clear:
    """A check that read ``columns`` and found nothing: the counts it read and the largest value of
    its statistic. It is no finding; it says that the absence of one is a reading, not a gap."""

    columns: list[str]
    counts: dict[str, int | None]
    statistic: dict[str, Any] | None = None


Found = Hit | Skip | Clear


@dataclass(frozen=True)
class Check:
    id: str
    category: Category
    severity: Severity
    run: Callable[[Table], list[Found]]
    reads_outcome: bool = False  # given the values of an outcome beside every other column
    own_column: bool = False  # given an outcome's values to read that column alone
    needs_shapes: bool = False  # reads the shape of each column: it cannot run without them
    # reads only which cells are empty: it counts them on every row, also when ``rows`` is set
    mask_only: bool = False


def shown_share(count: int, rows: int, min_cell: int) -> float:
    """``count / rows``, or ``min_cell / rows`` for a count between 1 and ``min_cell - 1``. A count
    that leaves fewer than ``min_cell`` of the rows shows as if ``min_cell`` were left."""
    if 0 < count < min_cell:
        count = min_cell
    elif count and 0 < rows - count < min_cell:
        count = rows - min_cell
    return round(count / rows, DECIMALS)
