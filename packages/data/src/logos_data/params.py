"""The thresholds of the check suite, in one object, and the screening view they build.

The defaults are those the dataset stage gives its screening, so a check reads a table here as it
does there. Every finding records the parameters of its check.

A Workspace keeps its own ``Params``: the defaults its record was opened under (``defaults``, the
Platform's and the project's configuration), with the changes of its record (``ParamsChange``)
laid over them, in order. A change names its reason and who made it. The rules
that keep the data honest have a bound in code that no change crosses (``INTEGRITY``): a cell is
never shown on fewer than five rows."""

from __future__ import annotations

from typing import Any

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from logos_data.objects import NO_REASON, ParamsChange
from logos_data.record import StudyRecord
from logos_data.screening.model import ScreeningArgs, Table

SUITE_VERSION = "1.3"


def _of(value: float, title: str, **bounds: Any) -> Any:
    """One limit: its value, and the words a person reads for it on a card."""
    return Field(value, title=title, **bounds)


class Params(BaseModel):
    model_config = ConfigDict(frozen=True)

    min_cell: int = _of(5, "Fewest rows a group needs before a check reads it", ge=1)
    max_levels: int = _of(30, "Most different values a column of groups may have")
    max_columns: int = _of(200, "Most columns a check of every pair reads")
    seal_fraction: float = _of(0.2, "Share of the rows kept aside unseen")
    repeated_share: float = _of(0.8, "Share of distinct rows below which a unit counts as repeated")
    # moved checks
    co_missing_jaccard: float = _of(0.5, "Overlap of the gaps of two columns that is reported")
    mcar_alpha: float = _of(0.01, "Significance level of the test that gaps are random")
    little_max_columns: int = _of(20, "Most columns the test of random gaps reads")
    floor_ceiling_share: float = _of(0.15, "Share of answers at one end of a scale to report")
    floor_ceiling_min_levels: int = _of(8, "Fewest steps of a scale read for answers at its ends")
    zero_excess_min: float = _of(0.1, "Share of zeros above the expected to report, for counts")
    zero_share_min: float = _of(0.2, "Share of zeros that is reported, for measures with decimals")
    rare_event_share: float = _of(0.05, "Share below which the smaller of two groups is rare")
    sparse_level_rows: int = _of(10, "Rows below which a group counts as too small")
    sparse_level_thin_rows: int = _of(32, "Rows below which comparing a group is unreliable")
    sparse_level_thin_even_ratio: float = _of(0.5, "Part of an even split that makes a group thin")
    sparse_level_thin_share: float = _of(0.5, "Share of thin groups in a column that is reported")
    ordinal_max_levels: int = _of(11, "Most steps of a scale of whole numbers")
    linear_vif: float = _of(10.0, "How strongly columns may repeat each other")
    linear_max_missing: float = _of(0.5, "Largest empty share of a column read for repetition")
    cluster_min_units: int = _of(10, "Fewest units needed to read a column as clusters")
    outlier_distance: float = _of(10.0, "Spreads from the middle at which a value is far out")
    cross_min_rows: int = _of(30, "Fewest rows a rule between columns is read on")
    cross_violation_max: float = _of(0.15, "Largest share of rows breaking a rule between columns")
    # new checks
    order_alpha: float = _of(0.01, "Significance level: does row order follow the result")
    end_code_gap_steps: float = _of(2.0, "Steps between a code at a column's end and the rest")
    # careless answers (detectors)
    longstring_share: float = _of(0.8, "Share of equal answers in a row that is careless")
    irv_max: float = _of(0.35, "Spread of a person's answers that is too small to be careful")
    careless_alpha: float = _of(0.001, "Significance level: is a set of answers unusual")
    max_change_breaks: int = _of(10, "Most breaks in time listed in one finding")
    # checks of the structure the roles name (suite: time_grid, attrition, unit_attributes)
    # a time column is read on a grid when at least this share of the steps between its distinct
    # times equal their median step: the median step is then the most common one, the series' own
    # step (a log of events has none, and its gaps are not read)
    time_grid_share: float = _of(0.5, "Share of equal time steps needed to read a regular rhythm")
    # a column constant within at least this share of the units is read as an attribute of the
    # unit, and the units it varies in are reported (a unit's attribute is constant within it:
    # Snijders and Bosker, Multilevel Analysis, ch. 2); the count is given, not judged
    unit_constant_share: float = _of(0.9, "Share of units with one fixed value in a column")
    # outcome relation
    permutations: int = _of(200, "Shuffles used to see what chance alone gives")
    noise_level: float = _of(0.05, "Significance level of the bar for chance")
    filled_min: float = _of(0.5, "Least filled share of a column compared with the result")
    max_candidates: int = _of(60, "Most columns compared with the result")
    leakage_q: float = _of(0.05, "Share of false alarms when testing for leaks", gt=0, lt=1)
    # screening thresholds (screening.model.ScreeningArgs says what each reads)
    # numeric oddities (numeric_anomalies)
    min_code_rows: int = _of(5, "Fewest rows that share a suspect code")
    min_code_share: float = _of(0.002, "Least share of rows that share a suspect code")
    max_negative_codes: int = _of(3, "Most different negative values that can all be codes")
    max_negative_share: float = _of(0.25, "Largest share of rows that negative codes can hold")
    code_distance: float = _of(10.0, "Spreads between a suspect code and the rest of the column")
    pattern_gap_steps: float = _of(2.0, "Steps between a code such as 999 and the next value")
    repeat_gap_steps: float = _of(10.0, "Steps between a repeated end value and the next value")
    repeat_ratio: float = _of(2.0, "Times as many rows as any value near a repeated end value")
    pattern_max_share: float = _of(0.05, "Largest share of rows that a code such as 999 can hold")
    near_copy_rows: int = _of(30, "Fewest rows two columns share to compare as copies")
    scale_tolerance: float = _of(0.25, "Distance from a power of ten allowed for a unit slip")
    scale_gap: float = _of(0.3, "Least share of the factor two units leave empty between them")
    item_block_min: int = _of(5, "Fewest questions of one scale that make a block")
    item_min_levels: int = _of(3, "Fewest steps of a question's scale")
    item_max_levels: int = _of(11, "Most steps of a question's scale")
    covariance_extra_rows: int = _of(10, "Extra rows needed to compare whole sets of answers")
    # cross rules (cross_rules)
    cross_gate_violation_max: float = _of(0.02, "Largest share of rows breaking an 'only if' rule")
    cross_conditional_violation_max: float = _of(0.02, "Rows, as a share, breaking a fill rule")
    cross_conditional_outside_max: float = _of(0.5, "Filled share allowed outside a fill rule")
    cross_sum_tolerance: float = _of(0.01, "Relative gap allowed between a total and its parts")
    cross_start_age: int = _of(14, "Youngest age at which a person can start a stage of life")
    cross_max_per_family: int = _of(10, "Most rules kept of each kind")
    cross_order_violation_max: float = _of(0.05, "Largest share of rows breaking an order rule")
    cross_order_min_rank_r: float = _of(0.3, "Least agreement of two columns in an order rule")
    max_sum_columns: int = _of(60, "Most columns searched for a total and its parts")
    max_gate_levels: int = _of(30, "Most groups of a column that decides whether another is filled")
    gate_outside_filled_min: float = _of(0.25, "Least filled share outside an 'only if' rule")
    part_nonzero_min: float = _of(0.5, "Least share of rows where a part of a total is not zero")
    # universes of the cleaning (multiverse)
    universe_cap: int = _of(32, "Most ways of cleaning that are compared")
    rows_shift: float = _of(0.05, "Change in row count between ways of cleaning to report")
    missing_shift: float = _of(0.05, "Change in empty cells between ways of cleaning to report")
    median_shift: float = _of(0.10, "Change of a median between ways of cleaning to report")
    # typing of an intake (intake)
    intake_categorical_max_levels: int = _of(20, "Most different texts in a column read as groups")
    intake_categorical_level_share: float = _of(0.5, "Different texts per cell in a group column")
    # scales of labels (scales)
    scale_min_levels: int = _of(3, "Fewest steps of an ordered scale")
    # label issues (mislabels)
    mislabel_folds: int = _of(5, "Parts the rows are split into when looking for wrong labels")
    # charts of the picture story (eda)
    chart_target: int = _of(10, "Charts in the picture story")
    min_column_charts: int = _of(2, "Fewest charts of single columns in the story")
    max_column_charts: int = _of(8, "Most charts of single columns in the story")
    max_bars: int = _of(12, "Most bars in the chart of one column")
    value_bars: int = _of(30, "Most different numbers drawn with one bar each")
    max_pairs_columns: int = _of(15, "Most columns of each kind compared in pairs")
    chart_grid: int = _of(20, "Cells on each side of a grid of counts")
    order_blocks: int = _of(20, "Blocks of rows drawn along the order")
    drawn_series: int = _of(4, "Most columns drawn along the order")
    strength_cap: float = _of(50.0, "Longest bar drawn for a link with the result")
    lineup_panels: int = _of(20, "Panels in which the real chart is hidden among shuffled ones")
    lineup_groups: int = _of(5, "Most groups drawn in that set of panels")
    hist_min_bins: int = _of(5, "Fewest bars of a histogram")
    hist_max_bins: int = _of(60, "Most bars of a histogram")
    hopkins_rows: int = _of(2000, "Most rows read to see whether the data fall into groups")
    #: How much a finding on a column makes its chart worth showing.
    chart_weights: tuple[tuple[str, int], ...] = (
        ("missing_word", 3),
        ("end_code", 3),
        ("mixed_types", 3),
        ("floor_ceiling", 2),
        ("zero_inflation", 2),
        ("rare_event", 1),
        ("sparse_levels", 1),
    )
    # source documents (dictionary)
    document_max_bytes: int = _of(10 * 1024 * 1024, "Largest document file taken, in bytes")
    document_read_chars: int = _of(4000, "Most characters one read of a document gives")
    document_search_hits: int = _of(10, "Most passages one search of a document gives")
    document_search_context: int = _of(200, "Characters shown on each side of a phrase found")
    # a line of a document is a row of the data when it holds this many values of one row (all of
    # them for a narrower table) and they are at least this share of its words
    document_row_values: int = _of(5, "Values of one row that make a line count as data")
    document_row_share: float = _of(0.5, "Share of such values that makes a line count as data")


#: The bounds of the integrity rules, by field: ``("min", v)`` no value below v, ``("max", v)`` no
#: value above it. Written here, not read from the defaults, so a default can move and they stay.
INTEGRITY: dict[str, tuple[str, float]] = {
    "min_cell": ("min", 5),  # the small-cell rule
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
    """Change one field of this record's ``Params``: it needs a field that exists, a value of the
    field's type and, for an integrity rule, one inside its bound (``INTEGRITY``). The change is
    appended; what depends on it is marked stale by the Workspace."""
    new = checked_value(field, value)
    current = params_of(record)
    old = getattr(current, field)
    if new == old:
        raise ParamsRefused(f"{field} is already {old!r}")
    number = sum(1 for _ in record.items(ParamsChange)) + 1
    why = reason.strip() or NO_REASON
    made = ParamsChange(field=field, old=old, new=new, reason=why, by=by, number=number)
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
        co_missing_jaccard=p.co_missing_jaccard,
        mcar_alpha=p.mcar_alpha,
        little_max_columns=p.little_max_columns,
        zero_excess_min=p.zero_excess_min,
        zero_share_min=p.zero_share_min,
        floor_ceiling_share=p.floor_ceiling_share,
        floor_ceiling_min_levels=p.floor_ceiling_min_levels,
        rare_event_share=p.rare_event_share,
        sparse_level_rows=p.sparse_level_rows,
        sparse_level_thin_rows=p.sparse_level_thin_rows,
        sparse_level_thin_even_ratio=p.sparse_level_thin_even_ratio,
        sparse_level_thin_share=p.sparse_level_thin_share,
        cluster_min_units=p.cluster_min_units,
        linear_vif=p.linear_vif,
        linear_max_missing=p.linear_max_missing,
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
