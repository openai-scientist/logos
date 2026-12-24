"""The thresholds of the check suite, in one object, and the screening view they build.

The defaults are those the dataset stage gives its screening, so a check reads a table here as it
does there. Every finding records the parameters of its check.

A Workspace keeps its own ``Params``: the defaults its record was opened under (``defaults``, the
Platform's and the project's configuration), with the changes of its record (``ParamsChange``)
laid over them, in order. A change names its reason and who made it. The rules
that keep the data honest have a bound in code that no change crosses (``INTEGRITY``): a cell is
never shown on fewer than five rows, and the false discovery rate of a correction is never looser
than 0.01."""

from __future__ import annotations

from typing import Any

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from logos_data.objects import ParamsChange
from logos_data.record import StudyRecord
from logos_data.screening.model import ScreeningArgs, Table

SUITE_VERSION = "1.2"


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
    # how many times the middle half of the dates a far date is away (three: a far-out value)
    date_distance: float = 3.0
    outlier_distance: float = 10.0
    # a value stands apart past the quartiles by ``apart_fence`` middle halves, across an empty
    # stretch of ``apart_stretch`` of them
    apart_fence: float = 1.5
    apart_stretch: float = 1.0
    skew_max: float = 0.5
    cross_min_rows: int = 30
    cross_violation_max: float = 0.15
    # new checks
    scale_ratio_min: float = 100.0  # largest over smallest range of the numeric features
    # p-value of a shuffle test of the row order below which the order follows the outcome
    order_alpha: float = 0.01
    end_code_gap_steps: float = 2.0  # steps of a column's own grid between an end code and the rest
    # wrapped detectors (suite 1.1)
    outlier_alpha: float = 0.001  # chi-square tail of the robust distance (MCD)
    isolation_score_max: float = -0.65  # isolation forest score below which a row is flagged
    change_penalty: float = 3.0  # PELT penalty, times log n
    longstring_share: float = 0.8  # share of a block's items in one run of one answer
    irv_max: float = 0.35  # standard deviation of one person's answers at or below which
    careless_alpha: float = 0.001  # chi-square tail of a response pattern's distance
    max_change_breaks: int = 10  # change points listed in a finding
    # checks of the structure the roles name (suite: time_grid, attrition, unit_attributes)
    # a time column is read on a grid when at least this share of the steps between its distinct
    # times equal their median step: the median step is then the most common one, the series' own
    # step (a log of events has none, and its gaps are not read)
    time_grid_share: float = 0.5
    # a column constant within at least this share of the units is read as an attribute of the
    # unit, and the units it varies in are reported (a unit's attribute is constant within it:
    # Snijders and Bosker, Multilevel Analysis, ch. 2); the count is given, not judged
    unit_constant_share: float = 0.9
    # outcome relation
    permutations: int = 200
    noise_level: float = 0.05
    filled_min: float = 0.5
    max_candidates: int = 60
    leakage_q: float = Field(0.05, gt=0, lt=1)  # false discovery rate of the leakage tests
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
    # numeric oddities (numeric_anomalies)
    min_code_rows: int = 5  # fewest rows that share a suspect code
    min_code_share: float = 0.002  # least share of the non-missing rows that share a suspect code
    max_negative_codes: int = 3  # most different negative values that can all be codes
    max_negative_share: float = 0.25  # most of the non-missing rows that negative codes can hold
    code_distance: float = 10.0  # robust spreads between a suspect code and the rest of the column
    # steps of the column's own grid between a pattern code and the next value
    pattern_gap_steps: float = 2.0
    pattern_max_share: float = 0.05  # most of the non-missing rows that a code of nines can hold
    # least absolute Pearson correlation of two columns that move together
    near_copy_r: float = 0.98
    near_copy_rows: int = 30  # fewest rows that hold both columns
    scale_group_rows: int = 30  # fewest rows of a group that is compared
    scale_max_levels: int = 20  # most levels of a column that groups the rows
    # a ratio from a fifth less to a quarter more counts as that power
    scale_tolerance: float = 0.25
    break_min_ratio: float = 1.5  # least change of the median at the point where the unit changes
    # how far the whole sides and the spreads may stray from that change
    break_tolerance: float = 0.25
    break_window: int = 3  # fewest levels of the ordered column on each side of the point
    break_min_share: float = 0.1  # least share of the filled rows on each side of the point
    break_level_rows: int = 5  # fewest filled rows of a level of the ordered column
    break_min_levels: int = 8  # fewest values of a column that orders the rows
    break_max_levels: int = 120  # most values of a column that orders the rows
    break_max_orders: int = 20  # most columns tried as the one that orders the rows
    # least share of the filled rows of an amount that are above zero
    money_positive_share: float = 0.95
    money_spread_min: float = 10.0  # least ratio of the 90th to the 10th percentile of an amount
    money_min_groups: int = 3  # fewest currencies compared
    # share of the levels of a column that start with a code to be a currency
    money_coded_share: float = 0.8
    rank_min_items: int = 3  # fewest columns of one name stem that make a ranking question
    rank_max: int = 20  # highest rank of an item of a ranking question
    # wrapped detectors: what each reads (detectors)
    item_block_min: int = 5  # fewest questions of one scale that make a block
    item_min_levels: int = 3  # fewest levels of a question's scale
    item_max_levels: int = 11  # most levels of a question's scale
    # fewest distinct values of a column a multivariate detector reads
    outlier_min_distinct: int = 20
    covariance_rows_per_column: int = 5  # rows per column the robust covariance (MCD) needs
    covariance_extra_rows: int = 10  # rows a covariance needs beyond those per column
    isolation_min_rows: int = 50  # fewest complete rows the isolation forest reads
    isolation_trees: int = 200  # trees of the isolation forest
    change_min_rows: int = 100  # fewest filled rows a change point is looked for in
    change_min_size: int = 20  # fewest rows between two change points
    change_min_step: int = 5  # rows between candidate positions, at least
    change_candidates: int = 100  # candidate positions of a change point, about
    # cross rules (cross_rules)
    cross_gate_violation_max: float = 0.02  # share of rows that may break a gate rule
    cross_conditional_violation_max: float = 0.02  # share of rows that may break a conditional rule
    cross_conditional_outside_max: float = 0.5  # most share filled outside a condition's levels
    cross_sum_tolerance: float = 0.01  # relative gap a total may have from its parts
    cross_start_age: int = 14  # youngest age at which a person can start a stage of life
    cross_max_per_family: int = 10  # rules kept of each family
    cross_order_violation_max: float = 0.05  # share of rows that may break an order of two numbers
    cross_order_min_rank_r: float = 0.3  # least rank correlation of two ordered columns that agree
    max_sum_columns: int = 60  # numeric columns searched for a total and its parts
    max_gate_levels: int = 30  # most levels of a column that gates or conditions another
    gate_outside_filled_min: float = 0.25  # least share filled outside the gate levels
    part_nonzero_min: float = 0.5  # least share of rows in which each part of a sum is not zero
    # universes of the cleaning (multiverse)
    universe_cap: int = 32  # universes computed; more is a limitation
    # relative move of the row count between universes that is a limitation
    rows_shift: float = 0.05
    missing_shift: float = 0.05  # move of a missing share, in share of cells, that is a limitation
    median_shift: float = 0.10  # relative move of a median between universes that is a limitation
    # typing of an intake (intake)
    intake_categorical_max_levels: int = 20  # most levels of a text column typed categorical
    # most levels per filled cell of a categorical column
    intake_categorical_level_share: float = 0.5
    # scales of labels (scales)
    scale_min_levels: int = 3  # fewest levels of an ordered scale
    # label issues (mislabels)
    mislabel_folds: int = 5  # folds of the out-of-fold predictions cleanlab reads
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
    # source documents (dictionary)
    document_max_bytes: int = 10 * 1024 * 1024  # largest document file taken
    document_read_chars: int = 4000  # most characters one read of a document gives
    document_search_hits: int = 10  # most passages one search of a document gives
    document_search_context: int = 200  # characters shown on each side of a found phrase
    # a line of a document is a row of the data when it holds this many values of one row (all of
    # them for a narrower table) and they are at least this share of its words
    document_row_values: int = 5
    document_row_share: float = 0.5


#: The bounds of the integrity rules, by field: ``("min", v)`` no value below v, ``("max", v)`` no
#: value above it. Written here, not read from the defaults, so a default can move and they stay.
INTEGRITY: dict[str, tuple[str, float]] = {
    "min_cell": ("min", 5),  # the small-cell rule
    "missing_model_alpha": ("max", 0.01),  # the false discovery rate of the predictor screen
    "document_row_values": ("max", 5),  # no row of data out of a document
    "document_row_share": ("max", 0.5),
}


class ParamsRefused(ValueError):
    """A change of ``Params`` that is not taken, with why."""


#: The thresholds a Platform or a project may give its data Workspaces as their defaults.
SETTABLE = tuple(f for f in Params.model_fields if f != "chart_weights")


def checked_value(field: str, value: Any) -> Any:
    """``value`` as ``field`` holds it, inside the bound of its integrity rule; ``ParamsRefused``
    with why."""
    if field not in SETTABLE:
        raise ParamsRefused(f"no threshold {field}")
    try:
        new = getattr(Params(**{field: value}), field)
    except ValueError as error:
        raise ParamsRefused(f"{field} cannot take {value!r}") from error
    bound = INTEGRITY.get(field)
    if bound is not None:
        side, limit = bound
        if (side == "min" and new < limit) or (side == "max" and new > limit):
            word = "below" if side == "min" else "above"
            raise ParamsRefused(f"{field} cannot go {word} {limit:g}: an integrity rule")
    return new


def params_of(record: StudyRecord) -> Params:
    """This record's ``Params``: the defaults it was opened under, with every ``ParamsChange``
    laid over them, in order."""
    values: dict[str, Any] = dict(getattr(record, "defaults", None) or {})
    for change in record.items(ParamsChange):
        values[change.field] = change.new  # type: ignore[attr-defined]
    return Params(**values)


def change_params(
    record: StudyRecord, field: str, value: Any, reason: str, by: str
) -> ParamsChange:
    """Change one field of this record's ``Params``: it needs a reason, a field that exists, a
    value of the field's type and, for an integrity rule, one inside its bound (``INTEGRITY``).
    The change is appended; what depends on it is marked stale by the Workspace."""
    if not reason.strip():
        raise ParamsRefused("a change of a threshold needs its reason")
    new = checked_value(field, value)
    current = params_of(record)
    old = getattr(current, field)
    if new == old:
        raise ParamsRefused(f"{field} is already {old!r}")
    number = sum(1 for _ in record.items(ParamsChange)) + 1
    made = ParamsChange(field=field, old=old, new=new, reason=reason.strip(), by=by, number=number)
    record.append(made)
    return made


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
        order_alpha=p.order_alpha,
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
