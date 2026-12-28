"""Check suite 1.1. Every check has an id and a version (``findings.CHECKS``), records its
parameters and seed in each finding, and leaves each finding's status ``unknown``: whether it is an
error or a signal is for someone to say.

The checks moved from the tables package are run as they were, over the measured columns with no
outcome among them; this module only turns what they return into findings. New checks: words that
stand for a missing value, exact duplicate rows, ranges of very different size, and, through the
seal's gate, whether the file is sorted by the outcome. After the seal, with an outcome: its
profile (the share of each class) and its relation with each other column against a noise bar
from shuffles; and the leakage check (``_leakage``): for every other column, mostly missing ones
too, whether holding a value at all goes with the outcome, and how well its values separate the
outcome, each with an effect size beside its p value. Suite 1.1 adds detectors wrapped from
libraries (``detectors``): rows far from the rest (MCD, isolation forest), change points along
the row order (PELT) and careless answers to a block of questions (longstring, IRV, Mahalanobis).
Every read of the outcome passes ``SealGate``, which refuses before a seal and otherwise gives the
exploration rows only and records a ``Look``.

The roles of the columns (``dictionary.ROLES``) name the structure some checks read
(``findings.NEEDS``): a time column's gaps and off-step times (``time_grid``); within each unit,
the order of its times and its repeated times (``unit_time_order``), and the units that leave
before the last time (``attrition``); a column constant within almost every unit that varies in a
few (``unit_attributes``); and the weights of a survey (``weights``): the cells that cannot weigh a
row, the largest over the smallest weight and Kish's effective sample size. Without its roles a
check is skipped as not applicable. The columns of the survey's design (weight, stratum, cluster)
are no part of the checks of far values, a unit's codes and a time no part of the structured
text, and with a unit declared no change point is looked for
along the row order, where the rows of several units follow each other.

A check that raises is recorded as skipped with the name of the error, never silently dropped."""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import replace

import numpy as np
import pandas as pd
from scipy import stats

from logos_data import leads
from logos_data.cells import is_class
from logos_data.cross_rules import alike_pairs, cross_rule_candidates
from logos_data.fdr import benjamini_hochberg
from logos_data.masks import MISSING_WORDS, dates_of
from logos_data.numeric_anomalies import NINES, extreme_values, scaled_rows, suspect_codes
from logos_data.objects import DatasetVersion, Finding
from logos_data.params import SUITE_VERSION, Params, screening_args, screening_table
from logos_data.screening import cells, completeness, distribution, structure
from logos_data.screening.model import shown_share
from logos_dataset import detectors, recheck, structured_text
from logos_dataset.facts import FACTS
from logos_dataset.findings import CLEAR, NEEDS, from_found, make, no_role, skipped
from logos_dataset.layers import frame_sha256
from logos_dataset.profile import SEVERAL_UNITS, Profile, View, declared_mask
from logos_dataset.seal import (
    NotSealed,
    SealGate,
    group_codes,
    orders,
    rows_digest,
    seed_of,
    unsure_dates,
)
from logos_dataset.steps import cell_key
from logos_dataset.structured_text import map_once

_NEGATIVE_CODE = re.compile(r"^(1|9+)$")
ZERO_AT_END = "zero_at_end"
LEVELS = "levels"  # under ``counts``: the rows of each level
SHARES = "shares"  # under ``statistics``: the share of each level
#: Passed as ``min_cell`` to the moved functions that withhold small counts: none is withheld
NO_SUPPRESSION = 1
NOT_SEALED = "not_sealed"
NO_OUTCOME = "no_outcome"
CHECK_FAILED = "check_failed"
#: The skip of a check of time on a column whose times keep no grid (a log of events).
NO_GRID = "no_regular_step"


def _guarded(check: str, run: Callable[[], list[Finding]]) -> list[Finding]:
    try:
        return run()
    except NotSealed:
        return [skipped(check, [], NOT_SEALED)]
    except detectors.NotApplicable as reason:
        return [skipped(check, [], str(reason))]
    except Exception as error:  # the message may quote a cell: only the error's name is kept
        return [skipped(check, [], f"{CHECK_FAILED}:{type(error).__name__}")]


# ---- checks over the measured columns, no outcome ------------------------------------------------


def _moved(view: View, groupings: list[str], p: Params, based_on: list[str]) -> list[Finding]:
    args = screening_args(p, view.numeric, view.of("datetime"), groupings)
    table = screening_table(view.typed, view.raw, view.numeric, view.categorical, args)
    extra = [g for g in groupings if g not in table.frame.columns]
    if extra:
        table = replace(table, frame=pd.concat([table.frame, view.typed[extra]], axis=1))
    found: list[Finding] = []
    try:
        single = replace(table, shapes=distribution.shapes(table))
    except Exception as error:
        single = table
        found.append(skipped("zero_inflation", [], f"{CHECK_FAILED}:{type(error).__name__}"))
    runs: list[tuple[str, Callable, object, tuple[str, ...]]] = [
        ("co_missing", completeness.co_missing, table, ("co_missing_jaccard",)),
        ("little_mcar", completeness.little_mcar, table, ("mcar_alpha", "little_max_columns")),
        ("floor_ceiling", distribution.floor_ceiling, single, ("floor_ceiling_share",)),
        ("zero_inflation", distribution.zero_inflation, single, ("zero_share_min",)),
        ("rounding", distribution.rounding, single, ("rounding_whipple",)),
        ("rare_event", distribution.rare_event, single, ("rare_event_share",)),
        ("sparse_levels", distribution.sparse_levels, single, ("sparse_level_rows",)),
        ("mixed_types", cells.mixed_types, single, ("mixed_type_min_share",)),
        ("linear_combination", structure.linear_combination, table, ("linear_vif",)),
        ("cluster_icc", structure.cluster_icc, table, ("cluster_icc_min", "cluster_min_units")),
    ]
    for check, run, view_table, names in runs:
        params = {n: getattr(p, n) for n in ("min_cell", *names)}
        found += _guarded(
            check,
            lambda r=run, t=view_table, c=check, q=params: from_found(
                c, r(t), params=q, based_on=based_on
            ),
        )
    return found


def _zero_heavy(numbers: pd.Series, p: Params) -> bool:
    filled = numbers.dropna()
    return len(filled) > 0 and float((filled == 0).mean()) >= p.zero_share_min


def _end_codes(view: View, p: Params, based_on: list[str]) -> list[Finding]:
    """Codes at an end of a numeric column: the moved ``suspect_codes``, and a run of nines above
    the rest at any share of the rows, at least ``end_code_gap_steps`` steps of the column's own
    grid from the next value, or a -1 or a negative run of nines below a column of no other
    negative value: there the sign is the gap, a -1 beside 0 as much as a -99. A zero is left to
    the zero checks when zeros are common: zeros that mean "none" are values, not missing. A rare
    zero below the rest is ``zero_at_end``: a real zero or a value not taken, for someone to say."""
    numeric = view.numeric
    params = {"min_cell": p.min_cell, "end_code_gap_steps": p.end_code_gap_steps}
    seen: set[tuple[str, float]] = set()
    found: list[Finding] = []
    for item in suspect_codes(view.typed, numeric, view.declared, NO_SUPPRESSION, p=p):
        value = -item["value"] if item["negative"] else item["value"]
        if value == 0 and _zero_heavy(view.typed[item["column"]], p):
            continue
        seen.add((item["column"], float(value)))
        rows = int((view.typed[item["column"]] == value).sum())
        found.append(
            make(
                "end_codes",
                ZERO_AT_END if value == 0 else "end_code",
                [item["column"]],
                counts={"n_rows": rows},
                statistics={"value": value, "source": "suspect_codes"},
                params=params,
                based_on=based_on,
            )
        )
    for column in numeric:
        numbers = view.typed[column].dropna()
        distinct = np.sort(numbers.unique())
        if len(distinct) < 3:
            continue
        for value, rest in ((distinct[-1], distinct[:-1]), (distinct[0], distinct[1:])):
            if (column, float(value)) in seen or not float(value).is_integer():
                continue
            text = str(int(abs(value)))
            coded = NINES.match(text) if value > 0 else value < 0 and _NEGATIVE_CODE.match(text)
            if not coded or (value < 0 and (rest < 0).any()):
                continue
            step = float(np.median(np.diff(rest))) if len(rest) > 1 else 0.0
            nearest = rest[-1] if value > 0 else rest[0]
            rows = int((numbers == value).sum())
            # below a column of no other negative value, the sign is the gap: a -1 beside 0
            gapped = value < 0 or abs(value - nearest) >= p.end_code_gap_steps * step
            if step <= 0 or not gapped or rows < p.min_cell:
                continue
            found.append(
                make(
                    "end_codes",
                    "end_code",
                    [column],
                    counts={"n_rows": rows, "n_filled": len(numbers)},
                    statistics={"value": float(value), "source": "end_sentinel"},
                    params=params,
                    based_on=based_on,
                )
            )
    return found


#: The roles of the survey's design: no part of the checks of far values.
DESIGN = ("weight", "stratum", "cluster")


def _texts(view: View) -> list[str]:
    """The columns read for a structure in their text: not a unit's codes nor a time, whose role
    already says what they are."""
    named = set(view.having("unit", "time"))
    return [c for c in view.features if c not in named]


def _measured_numbers(view: View) -> list[str]:
    """The numeric measured columns but those of the survey's design."""
    design = set(view.having(*DESIGN))
    return [c for c in view.numeric if c not in design]


def _extremes(view: View, p: Params, based_on: list[str]) -> list[Finding]:
    params = {
        "outlier_distance": p.outlier_distance,
        "skew_max": p.skew_max,
        "apart_fence": p.apart_fence,
        "apart_stretch": p.apart_stretch,
    }
    found = extreme_values(
        view.typed,
        _measured_numbers(view),
        view.declared,
        p.outlier_distance,
        p.skew_max,
        NO_SUPPRESSION,
        p.max_columns,
        p.ordinal_max_levels,
        p=p,
    )
    return [
        make(
            "extreme_values",
            "extreme_values",
            [item["column"]],
            counts={"n_beyond": item["n_beyond"], "n_apart": item["n_apart"]},
            statistics={k: item[k] for k in ("skew", "negative", "lopsided")},
            params=params,
            based_on=based_on,
        )
        for item in found
    ] + _far_dates(view, p, based_on)


def _far_dates(view: View, p: Params, based_on: list[str]) -> list[Finding]:
    """Dates far before or after the others: past the quartiles by ``date_distance`` times
    the time between them, as a year typed wrongly gives."""
    found = []
    for column in view.of("datetime"):
        times = dates_of(view.typed[column], view.day_first.get(column))
        first, third = times.quantile(0.25), times.quantile(0.75)
        reach = p.date_distance * (third - first)
        if not reach > pd.Timedelta(0):
            continue
        beyond = int(((times < first - reach) | (times > third + reach)).sum())
        if beyond:
            found.append(
                make(
                    "extreme_values",
                    "extreme_values",
                    [column],
                    counts={"n_beyond": beyond},
                    statistics={"basis": "dates"},
                    params={"date_distance": p.date_distance},
                    based_on=based_on,
                )
            )
    return found


def _unit_scale(view: View, p: Params, based_on: list[str]) -> list[Finding]:
    """Rows of a measure recorded in another unit (``scaled_rows``): how many, by which power of
    ten, and the bound past which a conversion (``convert_units``) changes them."""
    params = {"outlier_distance": p.outlier_distance, "scale_tolerance": p.scale_tolerance}
    found = scaled_rows(
        view.typed,
        _measured_numbers(view),
        view.declared,
        p.outlier_distance,
        p.min_cell,
        p.max_columns,
        p=p,
    )
    return [
        make(
            "unit_scale",
            "unit_scale",
            [item["column"]],
            counts={"n_rows": item["n_filled"], "n_scaled": item["n_rows"]},
            statistics={
                k: item[k] for k in ("side", "power", "bound", "edges", "back_median", "quartiles")
            },
            params=params,
            based_on=based_on,
        )
        for item in found
    ]


def _cross_rules(view: View, p: Params, based_on: list[str]) -> list[Finding]:
    params = {"min_rows": p.cross_min_rows, "violation_max": p.cross_violation_max}
    found = cross_rule_candidates(
        view.typed,
        anchors=view.features,
        mask_only=[],
        dates=view.of("datetime"),
        numeric=view.numeric,
        categorical=view.categorical,
        years=[],
        unit_groups=alike_pairs(view.typed, view.numeric, p),
        min_cell=p.min_cell,
        min_rows=p.cross_min_rows,
        violation_max=p.cross_violation_max,
        gate_violation_max=p.cross_gate_violation_max,
        conditional_violation_max=p.cross_conditional_violation_max,
        conditional_outside_max=p.cross_conditional_outside_max,
        sum_tolerance=p.cross_sum_tolerance,
        start_age=p.cross_start_age,
        max_per_family=p.cross_max_per_family,
        ordinal_max_levels=p.ordinal_max_levels,
        order_min_rank_r=p.cross_order_min_rank_r,
        p=p,
    )
    return [
        make(
            "cross_rules",
            "cross_rule",
            list(item["columns"]),
            counts={"n_rows": item["rows"], "n_violations": item["violations"]},
            statistics={"family": item["family"], "params": item.get("params", {})},
            params=params,
            based_on=based_on,
        )
        for item in found
    ]


def _missing_words(view: View, based_on: list[str]) -> list[Finding]:
    """Each column holding cells that stand for a missing value, with the rows of each. A column
    whose source declares its missing codes is read for those codes (``basis`` ``declared``); any
    other text column for the words of ``MISSING_WORDS`` (``basis`` ``fallback``)."""
    found: list[Finding] = []
    for column in view.features:
        cells = view.raw[column]
        declared = view.declared.get(column, [])
        if declared:
            text = cells.astype("string").str.strip()
            hits = pd.Series({c: int(declared_mask(cells, [c]).sum()) for c in declared})
            hits = hits[hits > 0]
            basis, words = "declared", list(declared)
        elif pd.api.types.is_string_dtype(cells) or cells.dtype == object:
            text = cells.astype("string").str.strip()
            hits = text[text.str.lower().isin(MISSING_WORDS)].value_counts()
            basis, words = "fallback", list(MISSING_WORDS)
        else:
            continue
        if hits.empty:
            continue
        levels = {str(word): int(n) for word, n in hits.items()}
        found.append(
            make(
                "missing_words",
                "missing_word",
                [column],
                counts={"n_rows": int(text.notna().sum()), LEVELS: levels},
                statistics={"words": sorted(levels), "basis": basis},
                params={"words": words, "basis": basis},
                based_on=based_on,
            )
        )
    return found


def _exact_duplicates(view: View, based_on: list[str]) -> list[Finding]:
    columns = view.features
    rows = view.raw[columns]
    repeated = rows.duplicated()
    copies = int(repeated.sum())
    kind = "exact_duplicates" if copies else CLEAR
    counts = {"n_rows": len(view.raw), "n_duplicates": copies}
    if copies:
        counts["n_only_in_copies"] = _only_in_copies(rows, repeated)
    return [make("exact_duplicates", kind, columns, counts=counts, based_on=based_on)]


def _only_in_copies(rows: pd.DataFrame, repeated: pd.Series) -> int:
    """The repeated rows that hold, in some column, a value no row outside their group of copies
    holds: two cases agreeing on every column by chance rarely share a value nobody else has."""
    group = rows.groupby(list(rows.columns), dropna=False, sort=False)[rows.columns[0]]
    size = group.transform("size")
    alone = pd.Series(False, index=rows.index)
    for column in rows.columns:
        alone |= rows.groupby(column, dropna=False, sort=False)[column].transform("size") == size
    return int((repeated & alone).sum())


def _label_variants(view: View, p: Params, based_on: list[str]) -> list[Finding]:
    """Each text column of at most ``max_levels`` labels with a label written more than one way
    (" East", "EAST", "east."): its rows in a spelling other than the label's most frequent one.
    The labels are not named: a rare spelling can single out a row."""
    read = [c for c in _texts(view) if c not in view.numeric]
    found = []
    for column in read:
        cells = view.raw[column]
        labels = map_once(cells.dropna().astype(str), recheck.spelled)
        if not 0 < labels.nunique() <= p.max_levels:
            continue
        rows, groups = recheck.label_variants(cells)
        if rows:
            filled = int(labels.ne("").sum())
            found.append(
                make(
                    "label_variants",
                    "label_variant",
                    [column],
                    counts={
                        "n_rows": filled,
                        "n_labels": int(labels.nunique()),
                        "n_spelled_apart": groups,
                        "n_in_variants": rows,
                    },  # fmt: skip
                    statistics={
                        "name": "variant_share",
                        "value": shown_share(rows, filled, p.min_cell),
                    },  # fmt: skip
                    params={"max_levels": p.max_levels},
                    based_on=based_on,
                )
            )
    if not found and read:
        found.append(make("label_variants", CLEAR, read, based_on=based_on))
    return found


def _open_dates(view: View, based_on: list[str]) -> list[Finding]:
    """Each time column whose dates can be read day first or month first, or are written in
    several ways: read wrongly, they put the rows in another order."""
    found = []
    for column in dict.fromkeys([*view.having("time"), *view.of("datetime")]):
        day_first = view.day_first.get(column)
        if unsure_dates(view.raw[column], day_first):
            found.append(
                make(
                    "structured_text",
                    "ambiguous_dates",
                    [column],
                    counts={"n_rows": int(view.raw[column].notna().sum())},
                    statistics={"formats": orders(view.raw[column], day_first)},
                    based_on=based_on,
                )
            )
    return found


def _intake_cells(
    view: View, version: DatasetVersion, p: Params, based_on: list[str]
) -> list[Finding]:
    """Each column with cells an earlier read (the platform's Intake) could not take as values:
    they are empty in this table, so no check of the cells sees them; they are numbers and words
    in one column as the file was written."""
    unreadable = version.reader_options.get("unreadable_by_column") or {}
    found = []
    for column, lost in sorted(unreadable.items()):
        if column not in view.raw.columns or not lost:
            continue
        texts = {}
        if isinstance(lost, dict):  # the texts lost, but the outcome's: no one has looked at it
            texts = lost["texts"] if column != view.outcome else {}
            lost = lost["cells"]
        levels = {t: n for t, n in texts.items() if n >= p.min_cell}
        rows = len(view.raw)
        found.append(
            make(
                "intake_cells",
                "mixed_types",
                [column],
                counts={
                    "n_rows": rows,
                    "n_minority": int(lost),
                    **({LEVELS: levels} if levels else {}),
                },
                statistics={
                    "name": "minority_share",
                    "value": shown_share(int(lost), rows, p.min_cell),
                    "kept_as": "empty: the Intake's ledger holds the text",
                },  # fmt: skip
                based_on=based_on,
            )
        )
    return found


def _scale_spread(view: View, p: Params, based_on: list[str]) -> list[Finding]:
    """The largest and the smallest range of the numeric measured columns; a finding when the
    largest is at least ``scale_ratio_min`` times the smallest."""
    ranges = {}
    for column in view.numeric:
        numbers = view.typed[column].dropna()
        spread = float(numbers.max() - numbers.min()) if len(numbers) else 0.0
        if spread > 0:
            ranges[column] = spread
    if len(ranges) < 2:
        return []
    widest = max(ranges, key=ranges.__getitem__)
    narrowest = min(ranges, key=ranges.__getitem__)
    ratio = ranges[widest] / ranges[narrowest]
    kind = "scale_spread" if ratio >= p.scale_ratio_min else CLEAR
    return [
        make(
            "scale_spread",
            kind,
            [widest, narrowest],
            statistics={
                "largest_range": round(ranges[widest], 6),
                "smallest_range": round(ranges[narrowest], 6),
                "ratio": round(ratio, 6),
            },
            params={"scale_ratio_min": p.scale_ratio_min},
            based_on=based_on,
        )
    ]


# ---- wrapped detectors (suite 1.1) --------------------------------------------------------------


def _flagged(
    check: str, kind: str, found: detectors.Flagged, params: dict, seed: int | None, based_on
) -> Finding:
    n = len(found.positions)
    return make(
        check,
        kind if n else CLEAR,
        found.columns,
        counts={"n_rows": found.used_rows, "n_flagged": n},
        statistics={**found.statistics, "rows_digest": rows_digest(found.positions)},
        params=params,
        seed=seed,
        based_on=based_on,
    )


def _on_columns(kind: str, view: View, columns: list[str], seed: int, p: Params, compute):
    """A detector's result, computed once for the same cells of the columns it reads (``FACTS``):
    a change of other columns, a cleaning step on a text column say, leaves it as it was."""
    key = (frame_sha256(view.typed[list(columns)]), tuple(columns), seed, SUITE_VERSION,
           p.model_dump_json())  # fmt: skip
    return FACTS.of(kind, key, compute)


def _seed_of(view: View, columns: list[str]) -> int:
    """The seed of a detector: of the cells it reads, not of the file. A column it does not read
    (the outcome, a text column a step changed) moves no row it flags."""
    return seed_of(frame_sha256(view.typed[list(columns)]))


def _multivariate(view: View, p: Params, based_on: list[str]) -> list[Finding]:
    columns = detectors.outlier_columns(view.typed, _measured_numbers(view), p.max_columns, p=p)
    seed = _seed_of(view, columns)
    mcd = _on_columns(
        "mcd", view, columns, seed, p,
        lambda: detectors.mcd_outliers(view.typed, columns, seed=seed, alpha=p.outlier_alpha, p=p),
    )  # fmt: skip
    return [
        _flagged("mcd", "multivariate_outlier", mcd, {"alpha": p.outlier_alpha}, seed, based_on)
    ]


def _isolation(view: View, p: Params, based_on: list[str]) -> list[Finding]:
    columns = detectors.outlier_columns(view.typed, _measured_numbers(view), p.max_columns, p=p)
    seed = _seed_of(view, columns)
    found = _on_columns(
        "isolation_forest", view, columns, seed, p,
        lambda: detectors.isolation_outliers(
            view.typed, columns, seed=seed, score_max=p.isolation_score_max, p=p
        ),
    )  # fmt: skip
    params = {"score_max": p.isolation_score_max}
    return [_flagged("isolation_forest", "multivariate_outlier", found, params, seed, based_on)]


def _change_points(view: View, p: Params, based_on: list[str]) -> list[Finding]:
    if view.having("unit"):
        raise detectors.NotApplicable(SEVERAL_UNITS)
    columns = detectors.outlier_columns(view.typed, view.numeric, p.max_columns, p=p)
    if not columns:
        raise detectors.NotApplicable("too_few_columns")
    found: list[Finding] = []
    params = {"penalty_per_log_n": p.change_penalty}
    for column in columns:
        try:
            breaks = detectors.change_points(
                view.typed[column], penalty_per_log_n=p.change_penalty, p=p
            )
        except detectors.NotApplicable as reason:
            found.append(skipped("change_points", [column], str(reason), params=params))
            continue
        n = len(view.typed)
        found.append(
            make(
                "change_points",
                "change_point" if breaks else CLEAR,
                [column],
                counts={"n_rows": n, "n_breaks": len(breaks)},
                statistics={
                    "at_share_of_rows": [round(b / n, 4) for b in breaks[: p.max_change_breaks]]
                },
                params=params,
                based_on=based_on,
            )
        )
    return found


def _careless(view: View, p: Params, based_on: list[str]) -> list[Finding]:
    items = detectors.item_block(view.typed, view.numeric, p=p)
    found = detectors.careless(
        view.typed,
        items,
        longstring_share=p.longstring_share,
        irv_max=p.irv_max,
        alpha=p.careless_alpha,
        p=p,
    )
    params = {
        "longstring_share": p.longstring_share,
        "irv_max": p.irv_max,
        "alpha": p.careless_alpha,
    }
    return [
        _flagged("careless", f"careless_{index}", flagged, params, None, based_on)
        for index, flagged in found.items()
    ]


# ---- the structure the roles name ---------------------------------------------------------------


def time_axis(cells: pd.Series, day_first: bool | None = None) -> pd.Series:
    """A time column as numbers on its own scale, empty where a cell is no time: dates as days,
    or as months (years) when every date is the first of a month (of January) at midnight;
    whole numbers ``yyyymm`` (six digits, a month from 1 to 12) as months; other numbers (a
    year, a wave) as they are."""
    numbers = pd.to_numeric(cells, errors="coerce")
    filled = numbers.dropna()
    text = cells.astype("string").str.strip()
    if len(filled) and len(filled) == int(text.notna().sum()):
        whole = bool((filled == np.round(filled)).all())
        months = filled % 100
        if whole and filled.between(100000, 999999).all() and months.between(1, 12).all():
            return (numbers // 100) * 12 + numbers % 100 - 1
        return numbers.astype(float)
    times = dates_of(text, day_first)
    held = times.dropna()
    if len(held) and (held == held.dt.normalize()).all() and (held.dt.day == 1).all():
        if (held.dt.month == 1).all():
            return times.dt.year.astype(float)
        return (times.dt.year * 12 + times.dt.month - 1).astype(float)
    return (times - pd.Timestamp(0)) / pd.Timedelta(days=1)


def _grid(axis: pd.Series, p: Params) -> float | None:
    """The step of a time axis: the median step between its distinct times, when at least
    ``time_grid_share`` of the steps equal it; None when the times keep no grid."""
    distinct = np.unique(axis.dropna().to_numpy(dtype=float))
    if len(distinct) < 3:
        return None
    steps = np.diff(distinct)
    step = float(np.median(steps))
    if step <= 0 or float(np.isclose(steps, step).mean()) < p.time_grid_share:
        return None
    return step


def _shown_time(cells: pd.Series, axis: pd.Series, value: float) -> str:
    """A time of the axis as the column writes it (its first cell at that time)."""
    at = axis.index[axis.to_numpy() == value]
    return str(cells.loc[at[0]]) if len(at) else repr(value)


def _time_grid(view: View, p: Params, based_on: list[str]) -> list[Finding]:
    """For each time column on a grid (``_grid``), the gaps between its distinct times (a step
    that is a whole number of the column's own step, more than one) with the steps they miss,
    and the steps off the grid."""
    params = {"time_grid_share": p.time_grid_share}
    found: list[Finding] = []
    for column in view.having("time"):
        axis = time_axis(view.raw[column], view.day_first.get(column))
        step = _grid(axis, p)
        if step is None:
            found.append(skipped("time_grid", [column], NO_GRID, params=params))
            continue
        distinct = np.unique(axis.dropna().to_numpy(dtype=float))
        ratios = np.diff(distinct) / step
        whole = np.isclose(ratios, np.round(ratios))
        gaps = whole & (np.round(ratios) > 1)
        off = int((~whole).sum())
        after = [_shown_time(view.raw[column], axis, t) for t in distinct[:-1][gaps]]
        found.append(
            make(
                "time_grid",
                "time_gaps" if gaps.any() or off else CLEAR,
                [column],
                counts={
                    "n_times": len(distinct),
                    "n_gaps": int(gaps.sum()),
                    "n_missing_times": int((np.round(ratios[gaps]) - 1).sum()),
                    "n_off_step": off,
                },
                statistics={"gaps_after": after[: p.max_change_breaks]},
                params=params,
                based_on=based_on,
            )
        )
    return found


def _units_and_times(view: View) -> tuple[np.ndarray, str, pd.Series]:
    """The unit of each row (its code over the unit columns), the first time column and its
    axis."""
    time = view.having("time")[0]
    axis = time_axis(view.raw[time], view.day_first.get(time))
    return group_codes(view.raw, view.having("unit")), time, axis


def _unit_time_order(view: View, p: Params, based_on: list[str]) -> list[Finding]:
    """Within each unit: the rows that repeat a time of their unit, and the units whose rows go
    back in time along the file."""
    codes, time, axis = _units_and_times(view)
    units = view.having("unit")
    rows = pd.DataFrame({"unit": codes, "time": axis.to_numpy()}).dropna()
    repeated = int(rows.duplicated(["unit", "time"], keep=False).sum())
    back = rows.groupby("unit")["time"].diff() < 0
    unordered = int(rows.loc[back, "unit"].nunique())
    n_units = int(pd.Series(codes).nunique())
    common = {"based_on": based_on}
    found = []
    if repeated:
        found.append(
            make(
                "unit_time_order",
                "unit_time_duplicate",
                [*units, time],
                counts={"n_rows": len(rows), "n_rows_repeating": repeated},
                **common,
            )
        )
    if unordered:
        found.append(
            make(
                "unit_time_order",
                "unit_time_unordered",
                [*units, time],
                counts={"n_units": n_units, "n_units_unordered": unordered},
                **common,
            )
        )
    if not found:
        found.append(
            make("unit_time_order", CLEAR, [*units, time], counts={"n_units": n_units}, **common)
        )
    return found


def _attrition(view: View, p: Params, based_on: list[str]) -> list[Finding]:
    """On a time grid, the units whose last time comes before the last time of the table, by the
    time they were last seen, and the units present at each time (for at most ``max_levels``
    times)."""
    codes, time, axis = _units_and_times(view)
    units = view.having("unit")
    params = {"time_grid_share": p.time_grid_share}
    if _grid(axis, p) is None:
        return [skipped("attrition", [*units, time], NO_GRID, params=params)]
    rows = pd.DataFrame({"unit": codes, "time": axis.to_numpy()}).dropna()
    last = rows.groupby("unit")["time"].max()
    final = float(rows["time"].max())
    left = last[last < final]
    cells = view.raw[time]
    statistics: dict = {
        "left_after": {
            _shown_time(cells, axis, t): int(n) for t, n in left.value_counts().sort_index().items()
        }
    }
    present = rows.groupby("time")["unit"].nunique()
    if len(present) <= p.max_levels:
        statistics["units_at"] = {_shown_time(cells, axis, t): int(n) for t, n in present.items()}
    return [
        make(
            "attrition",
            "attrition" if len(left) else CLEAR,
            [*units, time],
            counts={"n_units": int(len(last)), "n_units_left": int(len(left))},
            statistics=statistics,
            params=params,
            based_on=based_on,
        )
    ]


def _unit_attributes(view: View, p: Params, based_on: list[str]) -> list[Finding]:
    """Each column constant within at least ``unit_constant_share`` of the units of two filled
    rows or more (an attribute of the unit) that varies within some: the units it varies in."""
    units = view.having("unit")
    codes = group_codes(view.raw, units)
    skip = {*units, *view.having("time")}
    params = {"unit_constant_share": p.unit_constant_share}
    found: list[Finding] = []
    for column in view.features:
        if column in skip:
            continue
        rows = pd.DataFrame({"unit": codes, "value": view.typed[column].to_numpy()}).dropna()
        sizes = rows.groupby("unit")["value"].size()
        levels = rows.groupby("unit")["value"].nunique()[sizes >= 2]
        if len(levels) < p.min_cell:
            continue
        varying = int((levels > 1).sum())
        constant = 1 - varying / len(levels)
        if varying and constant >= p.unit_constant_share:
            found.append(
                make(
                    "unit_attributes",
                    "unit_attribute_varies",
                    [column, *units],
                    counts={"n_units": int(len(levels)), "n_units_varying": varying},
                    statistics={"constant_share": round(constant, 6)},
                    params=params,
                    based_on=based_on,
                )
            )
    return found or [make("unit_attributes", CLEAR, units, params=params, based_on=based_on)]


def _weights(view: View, p: Params, based_on: list[str]) -> list[Finding]:
    """For each weight column: the rows it cannot weigh (empty, zero or negative), the largest
    over the smallest positive weight and Kish's effective sample size, (sum w)^2 / sum w^2 over
    the positive weights (Kish 1965, Survey Sampling)."""
    found: list[Finding] = []
    for column in view.having("weight"):
        w = pd.to_numeric(view.typed[column], errors="coerce")
        positive = w[w > 0].to_numpy(dtype=float)
        empty, zero, negative = int(w.isna().sum()), int((w == 0).sum()), int((w < 0).sum())
        statistics: dict = {}
        if len(positive):
            kish = float(positive.sum() ** 2 / (positive**2).sum())
            statistics = {
                "max_over_min": round(float(positive.max() / positive.min()), 6),
                "kish_effective_n": round(kish, 3),
                "kish_share": round(kish / len(positive), 6),
            }
        invalid = empty + zero + negative
        found.append(
            make(
                "weights",
                "invalid_weights" if invalid else CLEAR,
                [column],
                counts={
                    "n_rows": len(w),
                    "n_invalid": invalid,
                    "n_empty": empty,
                    "n_zero": zero,
                    "n_negative": negative,
                },
                statistics=statistics,
                based_on=based_on,
            )
        )
    return found


#: The checks of the structure the roles name, each run only when its roles are declared.
STRUCTURE: dict[str, Callable[[View, Params, list[str]], list[Finding]]] = {
    "time_grid": _time_grid,
    "unit_time_order": _unit_time_order,
    "attrition": _attrition,
    "unit_attributes": _unit_attributes,
    "weights": _weights,
}


def _structure(view: View, p: Params, based_on: list[str]) -> list[Finding]:
    declared = {view.column_roles[c] for c in view.having(*{r for n in NEEDS.values() for r in n})}
    found: list[Finding] = []
    for check, run_check in STRUCTURE.items():
        if not set(NEEDS[check]) <= declared:
            found.append(skipped(check, [], no_role(check)))
            continue
        found += _guarded(check, lambda r=run_check: r(view, p, based_on))
    return found


# ---- checks that read the outcome, through the gate ---------------------------------------------


def _outcome_values(view: View, rows: pd.DataFrame, max_classes: int) -> tuple[pd.Series, bool]:
    """The outcome's cells on ``rows`` and whether they are read as numbers: numbers with
    decimals or with more than ``max_classes`` whole values. Fewer whole values are classes. The
    cells are those of the typed view: a declared missing code is empty, never a class."""
    cells = view.typed.loc[rows.index, view.outcome]
    numbers = pd.to_numeric(cells, errors="coerce")
    filled = numbers.dropna()
    whole = bool((filled == np.round(filled)).all())
    many = filled.nunique() > (max_classes if whole else 2)
    if numbers.notna().sum() == cells.notna().sum() and many:
        return numbers.astype(float), True
    if cells.dtype == object or pd.api.types.is_string_dtype(cells):
        text = cells.astype("string").str.strip()
        return text.where(text != ""), False
    return cells.map(lambda v: v if pd.isna(v) else _level(v)), False


def _level(value: object) -> str:
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


def _part(gate: SealGate) -> str:
    # no seal (the Workspace went without one) or the seal ``none``: every row was read
    return "all" if gate.seal is None or gate.seal.method == "none" else "exploration"


def _order_strength(position: np.ndarray, values: np.ndarray, numeric: bool) -> float:
    """The rank correlation of the row position with a numeric outcome, or the correlation ratio
    of the row position across the classes of a categorical one, given as the number of each
    row's class (the ratio does not depend on how the classes are numbered)."""
    if numeric:
        return abs(float(stats.spearmanr(position, values)[0]))
    sizes = np.bincount(values)
    means = np.bincount(values, weights=position) / sizes
    total = float(((position - position.mean()) ** 2).sum())
    between = float((sizes * (means - position.mean()) ** 2).sum())
    return float(np.sqrt(between / total)) if total > 0 else 0.0


def _sorted_by_outcome(
    view: View, gate: SealGate, p: Params, seed: int, based_on: list[str]
) -> list[Finding]:
    """Whether the row order follows the outcome on the exploration rows: the strength of the
    relation (``_order_strength``) against the same strength with the outcome shuffled over the
    rows (``scipy.stats.permutation_test``, ``p.permutations`` shuffles, seeded); it is a finding
    when the p-value is below ``p.order_alpha``."""
    rows = gate.exploration("sorted_by_outcome", [view.outcome])
    values, numeric = _outcome_values(view, rows, p.ordinal_max_levels)
    held = values.notna().to_numpy()
    position = np.arange(len(rows), dtype=float)[held]
    kept = (
        values[held].to_numpy(dtype=float) if numeric else pd.factorize(values[held].astype(str))[0]
    )
    name = "spearman_row_vs_outcome" if numeric else "eta_row_vs_outcome"
    strength = _order_strength(position, kept, numeric)
    test = stats.permutation_test(
        (kept,),
        lambda shuffled: _order_strength(position, shuffled, numeric),
        permutation_type="pairings",
        n_resamples=p.permutations,
        alternative="greater",
        random_state=seed,
    )
    chance = float(test.pvalue)
    kind = "sorted_by_outcome" if chance < p.order_alpha else CLEAR
    return [
        make(
            "sorted_by_outcome",
            kind,
            [view.outcome],
            counts={"n_rows": int(held.sum())},
            statistics={"name": name, "value": round(strength, 6), "p_value": round(chance, 6)},
            params={"order_alpha": p.order_alpha, "permutations": p.permutations},
            seed=seed,
            part=_part(gate),
            reads_outcome=True,
            based_on=based_on,
        )
    ]


def _outcome_profile(
    view: View, gate: SealGate, positive: str | None, p: Params, based_on: list[str]
) -> list[Finding]:
    rows = gate.exploration("outcome_profile", [view.outcome])
    values, numeric = _outcome_values(view, rows, p.ordinal_max_levels)
    filled = values.dropna()
    if numeric:
        q = filled.quantile([0.0, 0.25, 0.5, 0.75, 1.0]).round(6).tolist()
        statistics = {"quantiles_0_25_50_75_100": q, "mean": round(float(filled.mean()), 6)}
        counts = {"n_rows": len(rows), "n_filled": len(filled)}
        if doubtful := _doubtful(filled, view, p):
            counts["n_doubtful"] = doubtful
    else:
        tally = filled.map(cell_key).value_counts()
        levels = {str(k): int(v) for k, v in sorted(tally.items())}
        shares = {k: round(v / len(filled), 6) for k, v in levels.items()}
        counts = {"n_rows": len(rows), "n_filled": len(filled), LEVELS: levels}
        statistics = {SHARES: shares, "classes": len(levels), "positive": positive}
        if positive is not None:
            statistics["positive_share"] = shares.get(positive)
    counts |= _outcomes_of_copies(view, rows)
    if along := _along_the_file(filled, numeric, positive):
        statistics["along_the_file"] = along
    written = (
        []
        if numeric
        else structured_text.grouped(
            filled, view.outcome, based_on, part=_part(gate), reads_outcome=True
        )
    )
    return [
        *written,
        make(
            "outcome_profile",
            "outcome_profile",
            [view.outcome],
            counts=counts,
            statistics=statistics,
            part=_part(gate),
            reads_outcome=True,
            based_on=based_on,
        ),
    ]


def _doubtful(filled: pd.Series, view: View, p: Params) -> int:
    """How many values of a numeric outcome may be no value of it, read from that column alone:
    the few negative ones of a column otherwise never negative, and the codes at its ends."""
    negative = filled < 0
    doubtful = negative if negative.mean() <= p.max_negative_share else filled.isna()
    alone = pd.DataFrame({view.outcome: filled})
    for item in suspect_codes(alone, [view.outcome], view.declared, NO_SUPPRESSION, p=p):
        doubtful |= filled == (-item["value"] if item["negative"] else item["value"])
    return int(doubtful.sum())


def _along_the_file(filled: pd.Series, numeric: bool, positive: str | None) -> dict | None:
    """The outcome in five equal parts of the rows read, in the order of the file: its mean, or
    the share of the positive class (of the rarest one when none is named). It shows whether the
    outcome moves along the file; whether that order is time is the researcher's to say."""
    if len(filled) < 5 * MIN_BLOCK:
        return None
    of = None
    if numeric:
        values = filled
    else:
        tally = filled.map(cell_key).value_counts()
        if len(tally) != 2 and positive is None:
            return None
        of = positive if positive is not None else str(tally.index[-1])
        values = pd.Series(is_class(filled, of).astype(float), filled.index)
    blocks = [values.iloc[i] for i in np.array_split(np.arange(len(values)), 5)]
    return {
        "of": of,
        "rows": [len(b) for b in blocks],
        "values": [round(float(b.mean()), 6) for b in blocks],
    }


#: the fewest rows a part of the file holds to be shown on its own
MIN_BLOCK = 20
#: the outcome beside the features for one comparison: no column of a file has this name
OUTCOME_CELLS = "\x00outcome"


def _outcomes_of_copies(view: View, rows: pd.DataFrame) -> dict[str, int]:
    """Over the rows the gate gave: the groups of rows equal on every other column, those whose
    rows do not agree on the outcome, and the rows that repeat an earlier one, outcome included.
    Empty with no copy among them."""
    features = view.raw.loc[rows.index, view.features]
    copied = features.duplicated(keep=False)
    if not copied.any():
        return {}
    group = features[copied].groupby(list(features.columns), dropna=False, sort=False).ngroup()
    answers = view.raw.loc[group.index, view.outcome].groupby(group).nunique(dropna=False)
    whole = features[copied].assign(**{OUTCOME_CELLS: view.raw.loc[group.index, view.outcome]})
    return {
        "n_copy_groups": len(answers),
        "n_copy_groups_apart": int((answers > 1).sum()),
        "n_copies_with_outcome": int(whole.duplicated().sum()),
    }


def _outcome_relation(
    view: View, gate: SealGate, p: Params, seed: int, based_on: list[str]
) -> list[Finding]:
    measured = [*view.numeric, *view.categorical]
    candidates = measured[: p.max_candidates]
    # the columns past the cap are named, never dropped in silence (the coverage card lists them)
    capped = [{"column": c, "reason": "over_max_candidates"} for c in measured[p.max_candidates :]]
    rows = gate.exploration("outcome_relation", [view.outcome, *candidates], len(candidates))
    target, numeric = _outcome_values(view, rows, p.ordinal_max_levels)
    cells = [(c, view.typed.loc[rows.index, c], c in view.numeric) for c in candidates]
    answer = leads.scan(
        view.outcome,
        target,
        numeric,
        cells,
        min_cell=p.min_cell,
        max_levels=p.max_levels,
        filled_min=p.filled_min,
        permutations=p.permutations,
        seed=seed,
        level=p.noise_level,
    )
    bar = answer["noise_bar"]["p_value"]
    params = {"permutations": p.permutations, "level": p.noise_level, "candidates": len(cells)}
    common = {"params": params, "seed": seed, "part": _part(gate), "reads_outcome": True}
    found: list[Finding] = []
    above = [t for t in answer["tests"] if bar is not None and t["p_value"] < bar]
    for test in sorted(above, key=lambda t: (t["p_value"], t["column"])):
        found.append(
            make(
                "outcome_relation",
                "outcome_association",
                [test["column"], view.outcome],
                counts={"n_rows": test["n"]},
                statistics={
                    "p_value": test["p_value"],
                    "noise_bar": bar,
                    "label": "hypothesis, not tested",
                },
                based_on=based_on,
                **common,
            )
        )
    found.append(
        make(
            "outcome_relation",
            "noise_reference",
            [view.outcome],
            counts={"n_tested": len(answer["tests"]), "n_above_noise": len(above)},
            statistics={"noise_bar": bar, "skipped": [*answer["skipped"], *capped]},
            based_on=based_on,
            **common,
        )
    )
    return found


# ---- leakage ------------------------------------------------------------------------------------


def separation(test: dict) -> float:
    """An effect size on one scale from 0 (none) to 1: twice the distance of an AUC from one
    half, or the size of Cramér's V, epsilon squared or Spearman's rho."""
    raw = test.get("value")
    if raw is None:
        return 0.0
    value = float(raw)
    if not np.isfinite(value):
        return 0.0
    return 2 * abs(value - 0.5) if test.get("effect") == "auc" else abs(value)


def strengths(findings: list[Finding]) -> dict[str, float]:
    """The largest effect size the leakage check found for each column it tested."""
    out: dict[str, float] = {}
    for f in findings:
        if f.kind != "leakage_reference":
            continue
        for column, entry in f.statistics.get("columns", {}).items():
            tests = [entry[t] for t in ("missing", "values") if t in entry]
            out[column] = max([separation(t) for t in tests] or [0.0])
    return out


def _effect(name: str, value: float, p_value: float, n: int) -> dict:
    return {"effect": name, "value": round(float(value), 6), "p_value": float(p_value), "n": n}


def _auc(score: np.ndarray, groups: np.ndarray) -> dict | None:
    """The area under the ROC curve of ``score`` for the ``True`` group (Mann-Whitney U over the
    product of the group sizes), with the test's two-sided p value."""
    high, low = score[groups], score[~groups]
    if len(high) == 0 or len(low) == 0 or np.unique(score).size < 2:
        return None
    u, p_value = stats.mannwhitneyu(high, low, alternative="two-sided")
    return _effect("auc", u / (len(high) * len(low)), p_value, len(score))


def _cramers_v(a: pd.Series, b: pd.Series) -> dict | None:
    """Cramér's V of two sets of classes, with the chi-square test's p value."""
    table = pd.crosstab(a, b)
    if min(table.shape) < 2:
        return None
    chi2, p_value, _, _ = stats.chi2_contingency(table, correction=False)
    n = int(table.to_numpy().sum())
    return _effect("cramers_v", np.sqrt(chi2 / (n * (min(table.shape) - 1))), p_value, n)


def _epsilon_squared(values: pd.Series, groups: pd.Series) -> dict | None:
    """Epsilon squared of numbers across groups, with the Kruskal-Wallis test's p value."""
    parts = [v.to_numpy(dtype=float) for _, v in values.groupby(groups.to_numpy()) if len(v)]
    if len(parts) < 2 or values.nunique() < 2:
        return None
    h, p_value = stats.kruskal(*parts)
    n = len(values)
    return _effect("epsilon_squared", (h - len(parts) + 1) / (n - len(parts)), p_value, n)


def _spearman(x: pd.Series, y: pd.Series) -> dict | None:
    if x.nunique() < 2 or y.nunique() < 2:
        return None
    rho, p_value = stats.spearmanr(x, y)
    return _effect("spearman_rho", rho, p_value, len(x))


def _separation(x: pd.Series, is_number: bool, y: pd.Series, kind: str, positive: str | None):
    """How well ``x`` separates the outcome ``y`` (both on the same rows, filled)."""
    if kind == "binary":
        if is_number:
            return _auc(x.to_numpy(dtype=float), (y == positive).to_numpy())
        return _cramers_v(x.astype(str), y)
    if kind == "classes":
        if is_number:
            return _epsilon_squared(x.astype(float), y)
        return _cramers_v(x.astype(str), y)
    if is_number:
        return _spearman(x.astype(float), y)
    return _epsilon_squared(y, x.astype(str))


#: the consecutive blocks of rows, in the file's order, a separation is measured again within
WITHIN_BLOCKS = 5


def _strength(effect: dict) -> float:
    """How far an effect is from none, on its own scale: an AUC below a half separates too."""
    value = effect["value"]
    return max(value, 1 - value) if effect["effect"] == "auc" else value


def _within_order(
    x: pd.Series, is_number: bool, y: pd.Series, kind: str, positive: str | None, min_cell: int
) -> dict | None:
    """The separation measured again within each of ``WITHIN_BLOCKS`` consecutive blocks of the
    rows, in the file's order, and its median strength. Measured on all the rows at once, a
    column that only marks when a row came (a rate that changes month to month) separates an
    outcome whose rate changes with time; within a block it does not, and a model scored on a
    later block cannot use it. None when no block holds both outcomes on ``min_cell`` rows."""
    found = []
    for block in np.array_split(np.arange(len(x)), WITHIN_BLOCKS):
        part_x, part_y = x.iloc[block], y.iloc[block]
        if len(block) < min_cell or part_y.nunique() < 2:
            continue
        effect = _separation(part_x, is_number, part_y, kind, positive)
        if effect is not None:
            found.append(effect)
    if not found:
        return None
    return {
        "blocks": len(found),
        "values": [f["value"] for f in found],
        "median": round(float(np.median([_strength(f) for f in found])), 6),
    }


def _pure_levels(cells: pd.Series, y: pd.Series, codes: set[float], min_cell: int) -> dict | None:
    """Whether holding no value decides the outcome: of the rows with no value, and of the rows of
    each code at an end of the column (``codes``, the ``end_code`` findings: -1, 999 and kin),
    those groups of at least ``min_cell`` rows on which ``y`` takes one value only. How many,
    the rows they hold, whether the empty cells are one, and the p value of the most telling (the
    chance its rows share one outcome at random, times the groups tested). None when the outcome
    has one value or no group is pure. A value of the column itself is never such a group: a
    strong honest predictor has pure values at its ends too."""
    shares = y.astype(str).value_counts(normalize=True).to_numpy()
    if len(shares) < 2:
        return None
    outcome = y.astype(str).to_numpy()
    masks = [("missing", cells.isna().to_numpy())]
    if codes:
        numbers = pd.to_numeric(cells, errors="coerce").to_numpy(dtype=float)
        masks += [("code", numbers == code) for code in sorted(codes)]
    tested = [(name, mask) for name, mask in masks if mask.sum() >= min_cell]
    pure = [(name, mask) for name, mask in tested if np.unique(outcome[mask]).size == 1]
    if not pure:
        return None
    chance = min(float(np.sum(shares ** int(mask.sum()))) for _, mask in pure)
    return {
        "groups": len(pure),
        "groups_tested": len(tested),
        "rows": int(sum(mask.sum() for _, mask in pure)),
        "missing": any(name == "missing" for name, _ in pure),
        "p_value": min(1.0, chance * len(tested)),
    }


def _complete(test: dict | None) -> bool:
    """Whether a separation test found the outcome separated completely: an AUC of 0 or 1."""
    return bool(test) and test["effect"] == "auc" and test["value"] in (0.0, 1.0)


def _leakage(
    view: View,
    gate: SealGate,
    positive: str | None,
    p: Params,
    based_on: list[str],
    codes: dict[str, set[float]] | None = None,
) -> list[Finding]:
    """Leakage, on the exploration rows: for every column but the outcome, mostly missing ones
    too, two tests. ``missing``: whether the column holds a value at all goes with the outcome
    (a column filled only after the event is missing on the other rows). ``values``: how well its
    values separate the outcome where it holds one. Each gives an effect size (the AUC for a
    two-class outcome, else Cramér's V, epsilon squared or Spearman's rho) and its p value; they
    rank the columns for the timing questions, and ``leakage_reference`` holds them all.

    An association, however significant, is no sign of a leak: on many rows almost every column
    is significant, and a strong honest predictor looks the same. A leak shows where holding no
    value decides the outcome (``pure``: the empty cells, see ``_pure_levels``) or where the
    values separate the outcome completely. A code that decides it (a sentinel, a top code such
    as 99999) is kept under ``pure_codes`` for the agent to read: a special value is no leak by
    itself.
    The Benjamini-Hochberg procedure over those columns at ``p.leakage_q`` names each
    ``leakage_signal``. Whether a column is known before the outcome stays a timing question for
    every column: data alone cannot tell a leak from a strong predictor."""
    codes = codes or {}
    candidates = [str(c) for c in view.typed.columns if c != view.outcome]
    rows = gate.exploration("leakage", [view.outcome, *candidates], 2 * max(1, len(candidates)))
    target, numeric = _outcome_values(view, rows, p.ordinal_max_levels)
    held = target.notna()
    y = target[held]
    keys = y.map(cell_key)  # as the positive class is written
    classes = sorted(keys.unique())
    if numeric:
        kind, pos = "numeric", None
    elif len(classes) == 2:
        kind = "binary"
        pos = str(positive) if positive is not None and str(positive) in classes else classes[-1]
        y = keys
    else:
        kind, pos = "classes", None
        y = keys
    tests: dict[str, dict] = {}
    skipped_: list[dict] = []
    for name in candidates:
        cells = view.typed.loc[rows.index, name][held]
        missing = cells.isna()
        entry: dict = {"n_missing": int(missing.sum())}
        if 0 < missing.sum() < len(cells):
            if kind == "binary":
                entry["missing"] = _auc(missing.to_numpy(dtype=float), (y == pos).to_numpy())
            elif kind == "numeric":
                entry["missing"] = _auc(y.to_numpy(dtype=float), missing.to_numpy())
            else:
                entry["missing"] = _cramers_v(missing, y)
        filled = ~missing
        is_number = name in view.numeric
        if name not in view.numeric and name not in view.categorical:
            entry["values_skipped"] = view.roles.get(name, "unknown")
        elif filled.sum() < p.min_cell:
            entry["values_skipped"] = "too_few_rows"
        else:
            entry["values"] = _separation(cells[filled], is_number, y[filled], kind, pos)
            if entry["values"] is None:
                entry["values_skipped"] = "no_variation"
            else:
                entry["within_order"] = _within_order(
                    cells[filled], is_number, y[filled], kind, pos, p.min_cell
                )
        # only empty cells that decide the outcome name a leak: a code (a sentinel, a top code
        # such as 99999) that decides it is kept for the agent to read, never a signal by itself
        decided = _pure_levels(cells, y, set(), p.min_cell)
        if decided is not None:
            entry["pure"] = decided
        if codes.get(name):
            coded = _pure_levels(cells, y, codes[name], p.min_cell)
            if coded is not None and coded != decided:
                entry["pure_codes"] = coded
        if _complete(entry.get("values")):
            entry["pure"] = {**(decided or {}), "complete": True, "p_value": 0.0}
        entry = {k: v for k, v in entry.items() if v is not None}
        if "missing" in entry or "values" in entry:
            tests[name] = entry
        else:
            skipped_.append({"column": name, "reason": entry.get("values_skipped", "constant")})
    family = [(c, t) for c in tests for t in ("missing", "values") if t in tests[c]]
    adjusted = benjamini_hochberg([tests[c][t]["p_value"] for c, t in family])
    for (c, t), a in zip(family, adjusted, strict=True):
        tests[c][t]["p_adjusted"] = a
    common = {
        "params": {"q": p.leakage_q, "outcome_kind": kind, "tests": len(family)},
        "part": _part(gate),
        "reads_outcome": True,
        "based_on": based_on,
    }
    decisive = [c for c in tests if "pure" in tests[c]]
    for c, a in zip(
        decisive, benjamini_hochberg([tests[c]["pure"]["p_value"] for c in decisive]), strict=True
    ):
        tests[c]["pure"]["p_adjusted"] = a
    common["params"]["min_cell"] = p.min_cell
    found = [
        make(
            "leakage",
            "leakage_signal",
            [c, view.outcome],
            counts={"n_rows": int(len(y)), "n_missing": tests[c]["n_missing"]},
            statistics={t: tests[c][t] for t in ("missing", "values", "pure") if t in tests[c]},
            **common,
        )
        for c in sorted(decisive)
        if tests[c]["pure"]["p_adjusted"] <= p.leakage_q
    ]
    found.append(
        make(
            "leakage",
            "leakage_reference",
            [view.outcome],
            counts={"n_tested": len(tests), "n_found": len(found)},
            statistics={"columns": tests, "skipped": skipped_},
            **common,
        )
    )
    return found


# ---- the suite ----------------------------------------------------------------------------------


def _table_key(profile: Profile, version: DatasetVersion, p: Params) -> tuple:
    """What the checks that read no outcome depend on: the table read (its hash: a clean table
    has its own), the data version the findings are based on, the checks' version, the
    ``Params`` and the view the profile made of the table (its roles, its outcome kept out, its
    units)."""
    view = profile.view
    return (
        frame_sha256(view.raw),
        version.id,
        SUITE_VERSION,
        p.model_dump_json(),
        view.outcome,
        tuple(sorted(view.roles.items())),
        tuple(sorted(view.column_roles.items())),
        tuple(sorted(view.day_first.items())),
        tuple(profile.units),
    )


def table_checks(profile: Profile, version: DatasetVersion, p: Params) -> list[Finding]:
    """The checks of the suite that read no outcome, computed once for the same table, checks'
    version, ``Params`` and view (``FACTS``): MCD, isolation forest, change points and the rest
    give the same findings each time."""
    return list(FACTS.of("table_checks", _table_key(profile, version, p),
                         lambda: _table_checks(profile, version, p)))  # fmt: skip


def _table_checks(profile: Profile, version: DatasetVersion, p: Params) -> list[Finding]:
    view = profile.view
    based_on = [version.id]
    found: list[Finding] = _moved(view, list(profile.units), p, based_on)
    found += _guarded("end_codes", lambda: _end_codes(view, p, based_on))
    found += _guarded("extreme_values", lambda: _extremes(view, p, based_on))
    found += _guarded("unit_scale", lambda: _unit_scale(view, p, based_on))
    found += _guarded("cross_rules", lambda: _cross_rules(view, p, based_on))
    found += _guarded("missing_words", lambda: _missing_words(view, based_on))
    found += _guarded("exact_duplicates", lambda: _exact_duplicates(view, based_on))
    found += _guarded("scale_spread", lambda: _scale_spread(view, p, based_on))
    found += _guarded("label_variants", lambda: _label_variants(view, p, based_on))
    found += _guarded("intake_cells", lambda: _intake_cells(view, version, p, based_on))
    found += _guarded(
        "structured_text",
        lambda: structured_text.candidates(view.raw, _texts(view), p, based_on),
    )
    found += _guarded("structured_text", lambda: _open_dates(view, based_on))
    found += _guarded("mcd", lambda: _multivariate(view, p, based_on))
    found += _guarded("isolation_forest", lambda: _isolation(view, p, based_on))
    found += _guarded("change_points", lambda: _change_points(view, p, based_on))
    found += _guarded("careless", lambda: _careless(view, p, based_on))
    found += _structure(view, p, based_on)
    return found


def run(
    profile: Profile,
    version: DatasetVersion,
    gate: SealGate,
    *,
    positive: str | None = None,
    p: Params | None = None,
) -> list[Finding]:
    """Every check of the suite over the table of ``version``, after its profile. The outcome
    checks run only when the profile names an outcome; without a seal they are recorded as
    skipped (``not_sealed``)."""
    p = p or Params()
    view = profile.view
    based_on = [version.id]
    found: list[Finding] = [*profile.findings, *table_checks(profile, version, p)]
    if view.outcome is None:
        found += [skipped(c, [], NO_OUTCOME) for c in OUTCOME_CHECKS]
    else:
        sealed = based_on + ([gate.seal.id] if gate.seal is not None else [])
        seed = gate.seal.seed if gate.seal is not None else 0
        found += _guarded(
            "sorted_by_outcome", lambda: _sorted_by_outcome(view, gate, p, seed, sealed)
        )
        found += _guarded(
            "outcome_profile", lambda: _outcome_profile(view, gate, positive, p, sealed)
        )
        found += _guarded(
            "outcome_relation", lambda: _outcome_relation(view, gate, p, seed, sealed)
        )
        codes: dict[str, set[float]] = {}
        for f in found:
            if f.kind == "end_code" and f.columns:
                codes.setdefault(f.columns[0], set()).add(float(f.statistics["value"]))
        found += _guarded("leakage", lambda: _leakage(view, gate, positive, p, sealed, codes))
        # the relations to the outcome in the order of their effect size, the largest first
        size = strengths(found)
        related = [f for f in found if f.kind == "outcome_association"]
        related.sort(key=lambda f: -size.get(f.columns[0], 0.0))
        place = iter(related)
        found = [next(place) if f.kind == "outcome_association" else f for f in found]
    # a skip written by the guard carries no data version yet: it is one of this table's
    return [
        f if f.based_on else Finding(**{**f.model_dump(exclude={"id"}), "based_on": based_on})
        for f in found
    ]


OUTCOME_CHECKS = ("sorted_by_outcome", "outcome_profile", "outcome_relation", "leakage")
