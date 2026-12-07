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
    # screening thresholds (screening.model.ScreeningArgs says what each reads)
    missing_share_max: float = 0.5  # share of a column missing that is reported
    leakage_association: float = 0.95  # association with an outcome that is reported
    order_unconfirmed_association: float = 0.5  # association naming a column of unknown order
    missing_pattern_share: float = 0.05  # share of the rows in one pattern reported
    gated_open_min: float = 0.5  # filled share of the open levels of a gate
    gated_share_min: float = 0.05  # share of the rows the closed levels must hold
    gated_chance_max: float = 1e-6  # chance a level is empty only because the column often is
    completers_min_effect: float = 0.1  # correlation-scale gap between who answered
    completers_max_columns: int = 10  # most columns kept per outcome, strongest first
    break_off_core_fill: float = 0.5  # answered share that makes a column core
    break_off_tail_share: float = 0.3  # empty core columns at the end, for a stop
    break_off_min_columns: int = 10  # fewest core columns read for stopping
    break_off_share_min: float = 0.01  # share of the rows that stop to be reported
    missing_model_alpha: float = 0.01  # false discovery rate of the predictor screen
    missing_model_auc: float = 0.6  # AUC of the model of a mask that is reported
    missing_model_max_predictors: int = 10  # most predictors in that model
    long_text_ratio: float = 10.0  # times the median length of a column, for a long cell
    long_text_min_chars: int = 100  # a cell shorter than this is never long
    positivity_bound: float = 0.05  # preference for a contrast that counts as extreme
    positivity_share_max: float = 0.05  # share of extreme rows that is reported
    positivity_min_rows_per_parameter: float = 10.0  # rows per fitted parameter a model needs
    # charts of the picture story (eda)
    chart_target: int = 10  # charts in the story
    min_column_charts: int = 2  # column charts in the story, at least
    max_column_charts: int = 8  # and at most
    max_bars: int = 12  # bars of one categorical column; the rarer levels merge into "other"
    value_bars: int = 30  # a numeric column of at most this many values gets one bar per value
    max_pairs_columns: int = 15  # columns of each kind the relations read
    chart_grid: int = 20  # cells per side of a grid of counts
    order_blocks: int = 20  # blocks of rows along the order
    drawn_series: int = 4  # drifting columns drawn along the order
    strength_cap: float = 50.0  # -log10 p drawn at most this long
    lineup_panels: int = 20  # panels of a lineup, one of them real
    lineup_groups: int = 5  # groups of a column a lineup draws the outcome over
    hist_min_bins: int = 5  # fewest bins of a histogram
    hist_max_bins: int = 60  # most bins a histogram draws: a limit of the display
    hopkins_rows: int = 2000  # rows Hopkins' statistic of the components is read on
    #: How much a finding on a column makes its chart worth showing.
    chart_weights: tuple[tuple[str, int], ...] = (
        ("missing_word", 3),
        ("end_code", 3),
        ("mixed_types", 3),
        ("zero_at_end", 2),
        ("floor_ceiling", 2),
        ("zero_inflation", 2),
        ("extreme_values", 1),
        ("rounding", 1),
        ("rare_event", 1),
        ("sparse_levels", 1),
    )


def screening_args(p: Params, numeric: list[str], dates: list[str], groupings: list[str]) -> Any:
    """The thresholds the moved screening checks read, with no outcome among the columns."""
    return ScreeningArgs(
        numeric=numeric,
        dates=dates,
        groupings=groupings,
        min_cell=p.min_cell,
        max_levels=p.max_levels,
        max_columns=p.max_columns,
        missing_share_max=p.missing_share_max,
        leakage_association=p.leakage_association,
        order_unconfirmed_association=p.order_unconfirmed_association,
        missing_pattern_share=p.missing_pattern_share,
        co_missing_jaccard=p.co_missing_jaccard,
        gated_open_min=p.gated_open_min,
        gated_share_min=p.gated_share_min,
        gated_chance_max=p.gated_chance_max,
        completers_min_effect=p.completers_min_effect,
        completers_max_columns=p.completers_max_columns,
        break_off_core_fill=p.break_off_core_fill,
        break_off_tail_share=p.break_off_tail_share,
        break_off_min_columns=p.break_off_min_columns,
        break_off_share_min=p.break_off_share_min,
        mcar_alpha=p.mcar_alpha,
        little_max_columns=p.little_max_columns,
        missing_model_alpha=p.missing_model_alpha,
        missing_model_auc=p.missing_model_auc,
        missing_model_max_predictors=p.missing_model_max_predictors,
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
        long_text_ratio=p.long_text_ratio,
        long_text_min_chars=p.long_text_min_chars,
        cluster_min_units=p.cluster_min_units,
        cluster_icc_min=p.cluster_icc_min,
        drift_fraction=p.drift_fraction,
        drift_min_d=p.drift_min_d,
        drift_alpha=p.drift_alpha,
        linear_vif=p.linear_vif,
        linear_max_missing=p.linear_max_missing,
        positivity_bound=p.positivity_bound,
        positivity_share_max=p.positivity_share_max,
        positivity_min_rows_per_parameter=p.positivity_min_rows_per_parameter,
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
