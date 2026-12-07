"""The thresholds of the check suite, in one object, and the screening view they build.

The defaults are those the dataset stage gives its screening, so a check reads a table here as it
does there. Every finding records the parameters of its check."""

from __future__ import annotations

from typing import Any

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from logos_data.screening.model import ScreeningArgs, Table

SUITE_VERSION = "1.1"


class Params(BaseModel):
    model_config = ConfigDict(frozen=True)

    min_cell: int = Field(5, ge=1)  # fewest rows a check reads a level, a unit or a test on
    max_levels: int = 30
    max_columns: int = 200
    small_n: int = 500  # fewer rows than this: no confirmation part is recommended
    seal_fraction: float = 0.2
    # pre-seal structure
    drift_fraction: float = 1 / 3
    drift_min_d: float = 0.2
    drift_alpha: float = 0.01
    drift_min_columns: int = 2  # drifting columns that make a row order look like time
    repeated_share: float = 0.8  # distinct configurations below this share of distinct rows
    # moved checks
    co_missing_jaccard: float = 0.5
    mcar_alpha: float = 0.01
    little_max_columns: int = 20
    floor_ceiling_share: float = 0.15
    floor_ceiling_min_levels: int = 8
    zero_excess_min: float = 0.1
    zero_share_min: float = 0.2
    rounding_whipple: float = 1.5
    rounding_min_levels: int = 20
    rare_event_share: float = 0.05
    sparse_level_rows: int = 10
    sparse_level_thin_rows: int = 32
    sparse_level_thin_even_ratio: float = 0.5
    sparse_level_thin_share: float = 0.5
    mixed_type_min_share: float = 0.01
    ordinal_max_levels: int = 11
    linear_vif: float = 10.0
    linear_max_missing: float = 0.5
    cluster_min_units: int = 10
    cluster_icc_min: float = 0.1
    outlier_distance: float = 10.0
    skew_max: float = 0.5
    cross_min_rows: int = 30
    cross_violation_max: float = 0.15
    # new checks
    scale_ratio_min: float = 100.0  # largest over smallest range of the numeric features
    sorted_by_outcome_min: float = 0.5  # association of the row order with the outcome
    end_code_gap_steps: float = 2.0  # steps of a column's own grid between an end code and the rest
    # wrapped detectors (suite 1.1)
    outlier_alpha: float = 0.001  # chi-square tail of the robust distance (MCD)
    isolation_score_max: float = -0.65  # isolation forest score below which a row is flagged
    change_penalty: float = 3.0  # PELT penalty, times log n
    longstring_share: float = 0.8  # share of a block's items in one run of one answer
    irv_max: float = 0.35  # standard deviation of one person's answers at or below which
    careless_alpha: float = 0.001  # chi-square tail of a response pattern's distance
    max_change_breaks: int = 10  # change points listed in a finding
    # outcome relation
    permutations: int = 200
    noise_level: float = 0.05
    filled_min: float = 0.5
    max_candidates: int = 60


def screening_args(p: Params, numeric: list[str], dates: list[str], groupings: list[str]) -> Any:
    """The thresholds the moved screening checks read, with no outcome among the columns."""
    return ScreeningArgs(
        numeric=numeric,
        dates=dates,
        groupings=groupings,
        min_cell=p.min_cell,
        max_levels=p.max_levels,
        max_columns=p.max_columns,
        missing_share_max=0.5,
        leakage_association=0.95,
        order_unconfirmed_association=0.5,
        missing_pattern_share=0.05,
        co_missing_jaccard=p.co_missing_jaccard,
        gated_open_min=0.5,
        gated_share_min=0.05,
        gated_chance_max=1e-6,
        completers_min_effect=0.1,
        completers_max_columns=10,
        break_off_core_fill=0.5,
        break_off_tail_share=0.3,
        break_off_min_columns=10,
        break_off_share_min=0.01,
        mcar_alpha=p.mcar_alpha,
        little_max_columns=p.little_max_columns,
        missing_model_alpha=0.01,
        missing_model_auc=0.6,
        missing_model_max_predictors=10,
        ordinal_max_levels=p.ordinal_max_levels,
        zero_excess_min=p.zero_excess_min,
        zero_share_min=p.zero_share_min,
        floor_ceiling_share=p.floor_ceiling_share,
        floor_ceiling_min_levels=p.floor_ceiling_min_levels,
        rounding_whipple=p.rounding_whipple,
        rounding_min_levels=p.rounding_min_levels,
        rare_event_share=p.rare_event_share,
        sparse_level_rows=p.sparse_level_rows,
        sparse_level_thin_rows=p.sparse_level_thin_rows,
        sparse_level_thin_even_ratio=p.sparse_level_thin_even_ratio,
        sparse_level_thin_share=p.sparse_level_thin_share,
        mixed_type_min_share=p.mixed_type_min_share,
        long_text_ratio=10.0,
        long_text_min_chars=100,
        cluster_min_units=p.cluster_min_units,
        cluster_icc_min=p.cluster_icc_min,
        drift_fraction=p.drift_fraction,
        drift_min_d=p.drift_min_d,
        drift_alpha=p.drift_alpha,
        linear_vif=p.linear_vif,
        linear_max_missing=p.linear_max_missing,
        positivity_bound=0.05,
        positivity_share_max=0.05,
        positivity_min_rows_per_parameter=10.0,
    )


def screening_table(
    typed: pd.DataFrame,
    raw: pd.DataFrame,
    numeric: list[str],
    categorical: list[str],
    args: Any,
) -> Table:
    """The table the moved checks read: the measured columns and the dates, no outcome."""
    kept = [*numeric, *categorical, *(d for d in args.dates if d not in numeric)]
    return Table(typed[kept], numeric, categorical, args, raw=raw[kept])
