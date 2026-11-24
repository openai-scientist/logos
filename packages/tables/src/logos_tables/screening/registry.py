"""The registry of screening checks and the operation that runs them.

A check is given the values of an outcome only when it declares so. ``own_column`` is for a check
that reads each column alone, so an outcome's values relate to nothing but themselves;
``reads_outcome`` is for the check that relates a column to an outcome on purpose. Every other check
is given a table in which each filled cell of an outcome is one constant: it can see that an outcome
is missing on a row, and it cannot see what the outcome is. With ``rows`` both kinds read the
outcome's values on those rows alone."""

from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import numpy as np
import pandas as pd
from logos_contract.handoff_dataset import FLOOR_CEILING

from logos_tables.blind import Scan, associations, leakage_screen, unconfirmed_screen
from logos_tables.masks import coded_cells
from logos_tables.quality import suppress_together
from logos_tables.relations import UNKNOWN_COLUMN, _part_rows
from logos_tables.screening import cells, completeness, distribution, structure
from logos_tables.screening.model import (
    CHECK_FAILED,
    COMPLETENESS,
    CONFORMANCE,
    MAJOR,
    MINOR,
    NO_EXPLORATION_ROWS,
    NOT_FINITE,
    NOT_READ,
    NOT_ROWS,
    PLAUSIBILITY,
    Answer,
    Check,
    Found,
    Hit,
    ScreeningArgs,
    Skip,
    Table,
    shown_share,
)

_SHAPES = "shapes"  # the name under ``not_applicable`` of a failed reading of the shapes
MANY_LEVELS = "many_levels"  # a column of more levels than a check can read
GATED_MISSING = "gated_missing"  # the check of the levels of a column at which another is empty


def _value_completeness(table: Table) -> list[Found]:
    """Each column with at least ``missing_share_max`` of its rows missing, an outcome too (it
    reads each column's own mask): the field check ``measureValueCompleteness`` of the Data
    Quality Dashboard."""
    frame, a = table.frame, table.args
    rows = len(frame)
    found: list[Found] = []
    for column in [*table.numeric, *table.categorical]:
        missing = int(frame[column].isna().sum())
        if rows and missing and missing / rows >= a.missing_share_max:
            share = shown_share(missing, rows, a.min_cell)
            statistic = {"name": "missing_share", "value": share}
            found.append(Hit([column], {"n_missing": missing, "n_rows": rows}, statistic))
    return found


def _scan(table: Table, outcome: str, others: list[str]) -> Scan:
    """The association of each of ``others`` with ``outcome``, measured once for the checks that
    read it: it takes most of the time of both. A scan that raises is not kept, so each check
    meets the error itself."""
    key = (outcome, tuple(others), id(table.frame))
    with table.scans_lock:
        if key not in table.scans:
            table.scans[key] = associations(table.frame, outcome, others)
        return table.scans[key]


def _leakage(table: Table) -> list[Found]:
    """Each column whose association with an outcome reaches ``leakage_association``. The
    association stays here: only the pair of names leaves. The columns of too many levels to be
    measured against an outcome are named as not judged, and so are its dates and identifiers,
    which the check does not read."""
    frame, a = table.frame, table.args
    others = [c for c in [*table.numeric, *table.categorical] if c not in a.outcomes]
    aside = [c for c in [*a.dates, *a.identifiers] if c not in a.outcomes]
    found: list[Found] = []
    for outcome in a.outcomes:
        scan = _scan(table, outcome, others)
        flags, unread = leakage_screen(frame, outcome, others, a.leakage_association, scan)
        found += [Hit([outcome, flag["column"]], {}) for flag in flags]
        if unread:
            found.append(Skip([outcome, *unread], MANY_LEVELS))
        if aside:
            found.append(Skip([outcome, *aside], NOT_READ))
    return found


def _order_unconfirmed(table: Table) -> list[Found]:
    """Each column whose association with an outcome reaches ``order_unconfirmed_association``
    and is below the level at which ``leakage`` flags it. Nothing in the table says whether such a
    column was fixed before the outcome or recorded after it; the researcher says. It reads the
    outcome as ``leakage`` does and returns only the pair of names."""
    frame, a = table.frame, table.args
    others = [c for c in [*table.numeric, *table.categorical] if c not in a.outcomes]
    low, high = a.order_unconfirmed_association, a.leakage_association
    return [
        Hit([outcome, column], {})
        for outcome in a.outcomes
        for column in unconfirmed_screen(
            frame, outcome, others, low, high, _scan(table, outcome, others)
        )
    ]


def _outcome_zero_missing(table: Table) -> list[Found]:
    """Each pair of an outcome and a column that measures the same thing earlier where the outcome
    is 0 on rows at which the earlier column is above 0: such a 0 may be a missing value (a person
    who left before the last measure) and not a lowest score. Only counts of rows leave; nothing
    is recoded."""
    frame, a = table.frame, table.args
    found: list[Found] = []
    for outcome in a.outcomes:
        if outcome not in frame.columns:
            continue
        values = pd.to_numeric(frame[outcome], errors="coerce")
        filled = int(values.notna().sum())
        for column in a.earlier.get(outcome, []):
            if column not in frame.columns or column == outcome:
                continue
            before = pd.to_numeric(frame[column], errors="coerce")
            zero_after_positive = int(((values == 0) & (before > 0)).sum())
            if zero_after_positive:
                counts = {"n_rows": filled, "n_zero": zero_after_positive}
                share = shown_share(zero_after_positive, filled, a.min_cell)
                found.append(Hit([outcome, column], counts, {"name": "zero_share", "value": share}))
    return found


CHECKS: tuple[Check, ...] = (
    Check("value_completeness", COMPLETENESS, MINOR, _value_completeness, own_column=True),
    Check("leakage", PLAUSIBILITY, MAJOR, _leakage, reads_outcome=True),
    Check("outcome_zero_missing", PLAUSIBILITY, MAJOR, _outcome_zero_missing, reads_outcome=True),
    Check("order_unconfirmed", PLAUSIBILITY, MINOR, _order_unconfirmed, reads_outcome=True),
    Check("missing_pattern", COMPLETENESS, MINOR, completeness.missing_patterns),
    Check("co_missing", COMPLETENESS, MINOR, completeness.co_missing),
    Check("little_mcar", COMPLETENESS, MAJOR, completeness.little_mcar),
    Check("missing_model", COMPLETENESS, MAJOR, completeness.missing_model),
    Check(GATED_MISSING, COMPLETENESS, MINOR, completeness.gated_missing),
    Check("break_off", COMPLETENESS, MINOR, completeness.break_off),
    Check("blank_kinds", COMPLETENESS, MINOR, completeness.blank_kinds),
    Check("completers", COMPLETENESS, MINOR, completeness.completers),
    Check(
        "zero_inflation",
        PLAUSIBILITY,
        MINOR,
        distribution.zero_inflation,
        own_column=True,
        needs_shapes=True,
    ),
    Check(FLOOR_CEILING, PLAUSIBILITY, MAJOR, distribution.floor_ceiling, own_column=True),
    Check("rounding", PLAUSIBILITY, MINOR, distribution.rounding, own_column=True),
    Check("rare_event", PLAUSIBILITY, MAJOR, distribution.rare_event, own_column=True),
    Check("sparse_levels", PLAUSIBILITY, MINOR, distribution.sparse_levels, own_column=True),
    Check("infinite_values", CONFORMANCE, MINOR, cells.infinite_values, own_column=True),
    Check("mixed_types", CONFORMANCE, MINOR, cells.mixed_types, own_column=True),
    Check("unusual_text", CONFORMANCE, MINOR, cells.unusual_text, own_column=True),
    Check("cluster_icc", PLAUSIBILITY, MAJOR, structure.cluster_icc),
    Check("drift", PLAUSIBILITY, MAJOR, structure.drift),
    Check("linear_combination", PLAUSIBILITY, MAJOR, structure.linear_combination),
    Check("positivity", PLAUSIBILITY, MAJOR, structure.positivity),
)


def _typed(
    frame: pd.DataFrame, numeric: list[str], missing_codes: dict[str, list[str]]
) -> pd.DataFrame:
    """``frame`` with each declared missing code missing and each numeric column as numbers."""
    typed = frame.copy()
    for column, codes in missing_codes.items():
        if column in typed.columns:
            typed[column] = typed[column].mask(coded_cells(typed[column], codes))
    for column in numeric:
        numbers = pd.to_numeric(typed[column], errors="coerce").astype(float)
        typed[column] = numbers.where(np.isfinite(numbers))
    return typed


def _blanked(typed: pd.DataFrame, outcomes: list[str]) -> pd.DataFrame:
    """``typed`` with every filled cell of an outcome replaced by the same constant."""
    out = typed.copy()
    for column in outcomes:
        out[column] = np.where(typed[column].notna(), 1.0, np.nan)
    return out


def _prepared(typed: pd.DataFrame, a: ScreeningArgs) -> Table:
    aside = {*a.outcomes, *a.identifiers, *a.dates}
    numeric = [c for c in a.numeric if c not in aside]
    categorical = [
        str(c)
        for c in typed.columns
        if c not in aside
        and c not in a.numeric
        and not pd.api.types.is_datetime64_any_dtype(typed[c])
    ]
    return Table(_blanked(typed, a.outcomes), numeric, categorical, a)


def _single_columns(
    typed: pd.DataFrame, raw: pd.DataFrame, table: Table, outcomes: list[str]
) -> Table:
    """The view of a check that reads each column alone: ``outcomes`` with their values among the
    measured columns."""
    a = table.args
    numeric = [*table.numeric, *(c for c in outcomes if c in a.numeric)]
    categorical = [*table.categorical, *(c for c in outcomes if c not in a.numeric)]
    return Table(typed, numeric, categorical, a, raw=raw)


def _shapes_of(single: Table) -> tuple[Table, list[Answer]]:
    """``single`` with the shape of every numeric column; none when reading them failed."""
    try:
        return replace(single, shapes=distribution.shapes(single)), []
    except Exception:
        return single, [{"check_id": _SHAPES, "columns": [], "reason": CHECK_FAILED}]


def _gated(table: Table) -> tuple[Table, list[Answer]]:
    """``table`` with its gates; none, and a skipped check, when reading them failed."""
    try:
        return replace(table, gates=completeness.gates(table)), []
    except Exception:
        return table, [{"check_id": GATED_MISSING, "columns": [], "reason": CHECK_FAILED}]


def _results(check: Check, view: Table) -> list[Found]:
    """What ``check`` found over ``view``. A check that raises, or a number that is not finite and
    that the output firewall would refuse with the whole answer, leaves a reason in place of that
    result, and the other results stand."""
    try:
        found = check.run(view)
    except Exception:
        return [Skip([], CHECK_FAILED)]
    return [
        Skip(item.columns, NOT_FINITE)
        if isinstance(item, Hit) and not _all_finite(item.statistic)
        else item
        for item in found
    ]


def _all_finite(statistic: Answer | None) -> bool:
    numbers = [v for v in (statistic or {}).values() if isinstance(v, int | float)]
    return all(math.isfinite(v) for v in numbers)


def _entry(check: Check, hit: Hit, min_cell: int) -> Answer:
    rows = {k: v for k, v in hit.counts.items() if k not in NOT_ROWS}
    entry = {
        "check_id": check.id,
        "category": check.category,
        "severity": check.severity,
        "columns": hit.columns,
        "counts": {**hit.counts, **suppress_together(rows, min_cell)},
        "statistic": hit.statistic,
    }
    return {**entry, "levels": hit.levels} if hit.levels else entry


def _readable_rows(typed: pd.DataFrame, raw: pd.DataFrame, a: ScreeningArgs) -> pd.DataFrame:
    """The rows a check that reads an outcome may see: those of the parts ``a.rows`` names, or every
    row when none are named. The parts are drawn from the cells as the file gave them, as every
    other operation draws them, so the parts are the same parts."""
    return typed if a.rows is None else typed.loc[_part_rows(raw, a.rows).index]


def screening(frame: pd.DataFrame, args: Answer) -> Answer:
    """The operation ``screening``: every check of the registry over one table, with the thresholds
    of ``args``. The answer lists the findings and, under ``not_applicable``, the columns a check
    could not judge and why."""
    a = ScreeningArgs.model_validate(args)
    paired = {name for p in a.positivity for name in (p.exposure, *p.covariates)}
    named = {*a.numeric, *a.outcomes, *a.identifiers, *a.dates, *paired}
    if not named <= {str(c) for c in frame.columns}:
        return {"error": UNKNOWN_COLUMN}
    if a.rows is not None and a.rows.unit_column not in (None, *map(str, frame.columns)):
        return {"error": UNKNOWN_COLUMN}
    typed = _typed(frame, a.numeric, a.missing_codes)
    table, gate_skips = _gated(_prepared(typed, a))
    readable = _readable_rows(typed, frame, a)
    unreadable = a.rows is not None and readable.empty
    # with ``a.rows`` an outcome's own values are read on those rows alone, as every other read of
    # it: a count over every row less the count over those rows is the count over the rows that
    # confirm. The other columns keep every row.
    apart = a.outcomes if a.rows is not None else []
    single, skipped = _shapes_of(
        _single_columns(typed, frame, table, [c for c in a.outcomes if c not in apart])
    )
    outcome_view, outcome_skipped = _shapes_of(
        _single_columns(
            readable, frame.loc[readable.index], replace(table, numeric=[], categorical=[]), apart
        )
    )
    skipped += outcome_skipped + gate_skips
    shapes_failed = bool(skipped)
    findings: list[Answer] = []
    running = [c for c in CHECKS if not (shapes_failed and c.needs_shapes)]

    def run(check: Check) -> list[Found]:
        if unreadable and check.reads_outcome:
            # a check that reads an outcome has no row to read: it did not judge, which is not the
            # same as finding nothing
            return [Skip([], NO_EXPLORATION_ROWS)] if a.outcomes else []
        if check.reads_outcome:
            return _results(check, replace(table, frame=readable))
        if not check.own_column:
            return _results(check, table)
        if not apart:
            return _results(check, single)
        if unreadable:
            return [*_results(check, single), Skip(list(apart), NO_EXPLORATION_ROWS)]
        return [*_results(check, single), *_results(check, outcome_view)]

    # the checks only read their table: with threads they run side by side, and their results are
    # listed in the order of ``CHECKS`` as they are with one
    if a.threads > 1 and len(running) > 1:
        with ThreadPoolExecutor(max_workers=min(a.threads, len(running))) as pool:
            ran = list(pool.map(run, running))
    else:
        ran = [run(c) for c in running]
    results = {id(c): r for c, r in zip(running, ran, strict=True)}  # by object: ids may repeat
    for check in CHECKS:
        if id(check) not in results:
            # with no shape the check would answer with nothing, which reads as "looked and found
            # none": say that it did not run
            skipped.append({"check_id": check.id, "columns": [], "reason": CHECK_FAILED})
            continue
        for item in results[id(check)]:
            if isinstance(item, Skip):
                skipped.append(
                    {"check_id": check.id, "columns": item.columns, "reason": item.reason}
                )
            else:
                findings.append(_entry(check, item, a.min_cell))
    shapes = [
        {"column": c, "kind": kind} for c, kind in {**single.shapes, **outcome_view.shapes}.items()
    ]
    return {
        "screening": {
            "rows": len(typed),
            "shapes": shapes,
            "findings": findings,
            "not_applicable": skipped,
        }
    }
