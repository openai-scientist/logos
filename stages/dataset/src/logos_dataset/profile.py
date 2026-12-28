"""The profile before the seal. It never reads the outcome's values: the outcome column is set
aside before anything is computed, and only how many of its cells are empty is counted.

It gives each column's storage type, distinct values, missing share and suggested role; the
candidates for a key and for the unit of observation; the drift of the measured columns along the
row order; the repeated configurations (the same unit measured several times); and from these a
recommendation of how to keep a confirmation part aside:

- a column the researcher gave the role ``unit``: ``by_group`` on it; one of role ``time``:
  ``by_time`` on it (the roles come before anything read from the values, and need no outcome);
- a column of times: ``by_time`` on it;
- a repeated unit or configuration: ``by_group`` on it;
- fewer than ``small_n`` rows: ``none`` (the study stays exploratory);
- measured columns that drift along the row order: ``tail_by_order``;
- otherwise ``random``.

A drift along the row order alone comes after the small-table rule, since a file sorted by its
outcome drifts the same way as a file ordered in time, and the outcome cannot be read here. A
unit candidate whose own values drift along the row order is a period of time (a monthly index),
not a unit: it counts as order, not as a group.

A column of role ``unit`` is read as an identifier and one of role ``time`` as a time, however
they are written (a code ``P0001`` or a number, a date, a year or ``yyyymm``). The columns of
role ``outcome`` or ``measure`` are no part of a configuration. With a unit declared, the rows of
several units follow each other in the file, so a drift along the row order is not read.

Every other column declared an outcome is set aside the same way: it is in the list of columns,
with only its empty cells counted, and in no frame of the view, so no check reads it."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
import pandas as pd

from logos_data import keys, units
from logos_data.harmonise import numbers_of
from logos_data.masks import NUMERIC_SHARE, coded_cells, date_format, dates_of
from logos_data.objects import Column, Finding, Method
from logos_data.params import Params, screening_args, screening_table
from logos_data.row_groups import row_groups
from logos_data.screening import structure
from logos_data.unit_icc import intraclass
from logos_dataset.findings import from_found, make, skipped
from logos_dataset.layers import Ingested
from logos_dataset.seal import orderable, unsure_dates
from logos_dataset.steps import Outcomes, protected_of

DATE_SHARE = 0.9  # share of a column's filled cells that read as dates in its format: a date column
MEASURED = ("binary", "categorical", "discrete", "continuous")
#: The skip of the checks along the row order when a unit is declared: the rows of several units
#: follow each other, so the row order is no order of time.
SEVERAL_UNITS = "rows_of_several_units"


@dataclass
class View:
    """The table as the checks read it. ``raw`` holds the cells of layer 1; ``typed`` the same
    cells with the declared missing codes empty, numeric columns as numbers and text stripped
    (an empty text is empty). The outcome is in neither frame's measured columns."""

    raw: pd.DataFrame
    typed: pd.DataFrame
    roles: dict[str, str]
    outcome: str | None
    declared: dict[str, list[str]]
    value_labels: dict[str, dict[str, str]]
    column_roles: dict[str, str] = field(default_factory=dict)  # the roles of ``dictionary``
    #: whether the day comes first in a column's dates, where its meaning says it
    day_first: dict[str, bool] = field(default_factory=dict)

    def of(self, *roles: str) -> list[str]:
        return [c for c, r in self.roles.items() if r in roles and c != self.outcome]

    def having(self, *roles: str) -> list[str]:
        """The columns given one of ``roles`` (``dictionary.ROLES``), in the table's order."""
        return [
            str(c)
            for c in self.raw.columns
            if self.column_roles.get(str(c)) in roles and c != self.outcome
        ]

    @property
    def features(self) -> list[str]:
        return [c for c in self.raw.columns if c != self.outcome]

    @property
    def numeric(self) -> list[str]:
        return self.of("discrete", "continuous")

    @property
    def categorical(self) -> list[str]:
        return self.of("binary", "categorical")

    def dates(self, column: str) -> pd.Series:
        """A column of dates as times, in the order its meaning says."""
        return dates_of(self.typed[column], self.day_first.get(column))

    @property
    def timed(self) -> pd.DataFrame:
        """``typed`` with its columns of dates as times."""
        return self.typed.assign(**{c: self.dates(c) for c in self.of("datetime")})

    def without(self, columns: list[str]) -> View:
        """The view with ``columns`` taken out of every frame and role."""
        if not columns:
            return self
        return replace(
            self,
            raw=self.raw.drop(columns=columns),
            typed=self.typed.drop(columns=columns),
            roles={c: r for c, r in self.roles.items() if c not in columns},
        )


@dataclass
class Recommendation:
    method: Method
    fraction: float
    columns: list[str]
    reason: str
    based_on: list[str] = field(default_factory=list)


@dataclass
class Profile:
    view: View
    columns: list[Column]
    findings: list[Finding]
    recommendation: Recommendation
    units: list[str] = field(default_factory=list)  # unit candidates that are no period of time


def _text(series: pd.Series) -> pd.Series:
    text = series.astype("string").str.strip()
    return text.where(text != "")


def _is_number_column(series: pd.Series) -> tuple[bool, pd.Series]:
    if pd.api.types.is_bool_dtype(series):
        return False, series
    if pd.api.types.is_numeric_dtype(series):
        return True, series.astype(float)
    text = _text(series)
    present = text.dropna()
    if present.empty:
        return False, text
    numbers = numbers_of(text)
    # a number written with a leading zero ("00123") is a code: as a number it would lose it
    padded = present.str.strip().str.match(r"^[+-]?0\d")
    read = numbers[present.index].notna() & ~padded
    return bool(read.mean() >= NUMERIC_SHARE), numbers


def _is_date(series: pd.Series) -> bool:
    if pd.api.types.is_datetime64_any_dtype(series):
        return True
    if pd.api.types.is_numeric_dtype(series):
        return False
    present = _text(series).dropna()
    if present.empty:
        return False
    found = date_format(present)
    if found is None:
        return False
    return bool(pd.to_datetime(present, errors="coerce", format=found).notna().mean() >= DATE_SHARE)


def role_of(series: pd.Series, max_levels: int) -> str:
    """The suggested role of a column, from its values alone."""
    present = series.dropna()
    if pd.api.types.is_string_dtype(series) or series.dtype == object:
        present = _text(series).dropna()
    n, distinct = len(present), present.nunique()
    if distinct <= 1:
        return "constant"
    if _is_date(series):
        return "datetime"
    numeric, numbers = _is_number_column(series)
    if numeric:
        values = numbers.dropna()
        whole = bool((values == np.round(values)).all())
        if values.nunique() == 2:
            return "binary"
        if whole and len(values) >= 20 and values.nunique() == len(values):
            return "identifier"
        if whole and values.nunique() <= 25:
            return "discrete"
        return "continuous"
    if distinct == 2:
        return "binary"
    if n >= 20 and distinct > 0.5 * n:
        return "identifier" if float(present.str.len().mean()) < 20 else "text"
    return "categorical" if distinct <= max_levels else "text"


SCALES = {
    "binary": "nominal",
    "categorical": "nominal",
    "discrete": "ordinal_or_count",
    "continuous": "interval_or_ratio",
    "datetime": "time",
}


def declared_mask(series: pd.Series, codes: list[str]) -> pd.Series:
    """True for each cell holding a declared missing code: a single code (``9``) or a range
    (``97..99``, both ends included)."""
    single = [c for c in codes if ".." not in c]
    mask = coded_cells(series, single) if single else pd.Series(False, index=series.index)
    numbers = pd.to_numeric(series, errors="coerce")
    for code in codes:
        if ".." in code:
            low, high = (float(x) for x in code.split(".."))
            mask = mask | numbers.between(low, high).fillna(False).astype(bool)
    return mask.astype(bool)


#: What a column of a structural role is read as, whatever its values look like.
READ_AS = {"unit": "identifier", "time": "datetime"}


def view_of(ingested: Ingested, outcome: Outcomes, max_levels: int) -> View:
    """The view the checks read. ``outcome``: the outcome, or every column declared one (the first
    the outcome the checks read through the gate); the others are in no frame of the view."""
    full = _full_view(ingested, outcome, max_levels)
    return full.without(protected_of(outcome)[1:])


def _full_view(
    ingested: Ingested,
    outcome: Outcomes,
    max_levels: int,
    roles: dict[str, str] | None = None,
) -> View:
    """The view with every column, each outcome of role ``outcome`` and never typed."""
    protected = protected_of(outcome)
    outcome = protected[0] if protected else None
    roles_given = {str(k): v for k, v in (roles or {}).items() if k in ingested.frame.columns}
    readable = ingested.readable
    raw = readable.frame
    declared = readable.declared_missing
    typed: dict[str, pd.Series] = {}
    roles: dict[str, str] = {}
    for name in raw.columns:
        series = raw[name]
        if declared.get(name):
            series = series.mask(declared_mask(series, declared[name]))
        if name in protected:
            roles[name] = "outcome"
            typed[name] = series
            continue
        roles[name] = READ_AS.get(roles_given.get(str(name), ""), "") or role_of(series, max_levels)
        numeric, numbers = _is_number_column(series)
        if roles[name] in ("discrete", "continuous") or (roles[name] == "binary" and numeric):
            typed[name] = numbers.astype(float)
        elif pd.api.types.is_string_dtype(series) or series.dtype == object:
            typed[name] = _text(series)
        else:
            typed[name] = series
    return View(
        raw=raw,
        typed=pd.DataFrame(typed, index=raw.index),
        roles=roles,
        outcome=outcome,
        declared=declared,
        value_labels=readable.value_labels,
        column_roles=roles_given,
    )


def columns_of(view: View, version_id: str) -> list[Column]:
    out: list[Column] = []
    rows = len(view.raw)
    for name in view.raw.columns:
        cells = view.typed[name]
        missing = int(cells.isna().sum())
        is_outcome = view.roles[name] == "outcome"
        out.append(
            Column(
                name=str(name),
                storage_type=str(view.raw[name].dtype),
                role_suggested=view.roles[name],
                role_confirmed="outcome" if is_outcome else None,
                scale=SCALES.get(view.roles[name]),
                distinct=None if is_outcome else int(cells.nunique()),
                missing=missing,
                missing_share=round(missing / rows, 6) if rows else 0.0,
                value_labels=view.value_labels.get(name, {}),
                declared_missing=view.declared.get(name, []),
                based_on=[version_id],
            )
        )
    return out


def _codes(frame: pd.DataFrame) -> np.ndarray:
    """Each column as integer codes, an empty cell as its own code."""
    return np.column_stack(
        [pd.factorize(frame[c], use_na_sentinel=False)[0] for c in frame.columns]
    ).astype(np.int64)


def repeated_configuration(view: View, p: Params, based_on: list[str]) -> list[Finding]:
    """For each discrete or categorical measured column, the configurations of every other measured
    column: when there are fewer than ``repeated_share`` as many as distinct rows, the same unit
    (a mix, a patient) holds several rows that differ in that column (an age, a visit). A column
    of role ``outcome`` or ``measure`` is measured on the unit, never part of what names it."""
    named = set(view.having("outcome", "measure"))
    measured = [c for c in view.of(*MEASURED) if c not in named]
    if len(measured) < 2 or view.raw.empty:
        return []
    codes = _codes(view.typed[measured])
    distinct_rows = len(row_groups(codes)[0])
    params = {"repeated_share": p.repeated_share}
    found: list[Finding] = []
    for j, column in enumerate(measured):
        if view.roles[column] not in ("discrete", "categorical", "binary"):
            continue
        rest = np.delete(codes, j, axis=1)
        _, _, sizes = row_groups(rest)
        configurations = len(sizes)
        if configurations >= p.repeated_share * distinct_rows:
            continue
        repeated = sizes > 1
        others = [c for c in measured if c != column]
        found.append(
            make(
                "repeated_configuration",
                "repeated_configuration",
                [column, *others],
                counts={
                    "n_rows": len(view.raw),
                    "n_configurations": configurations,
                    "n_repeated_configurations": int(repeated.sum()),
                    "n_rows_in_repeated": int(sizes[repeated].sum()),
                },
                statistics={"varies": column, "configuration_columns": others},
                params=params,
                based_on=based_on,
            )
        )
    return sorted(found, key=lambda f: f.counts["n_configurations"])


def _drift(view: View, p: Params, based_on: list[str]) -> list[Finding]:
    if view.having("unit"):
        return [skipped("drift", [], SEVERAL_UNITS, based_on=based_on)]
    args = screening_args(p, view.numeric, view.of("datetime"), [])
    table = screening_table(view.timed, view.raw, view.numeric, view.categorical, args)
    params = {k: getattr(p, k) for k in ("drift_fraction", "drift_min_d", "drift_alpha")}
    return from_found("drift", structure.drift(table), params=params, based_on=based_on)


def _fractional(cells: pd.Series) -> bool:
    """Whether every cell is a number and some have a fraction."""
    numbers = pd.to_numeric(cells, errors="coerce")
    return bool(numbers.notna().all() and (numbers % 1 != 0).any())


def _keys_and_units(view: View, based_on: list[str]) -> list[Finding]:
    """Key candidates: columns filled and different on every row, except numbers with a fraction,
    which a measure on a continuous scale is on almost every row and a key never is. Unit
    candidates: the columns that repeat and behave as a unit, read from identifiers, measured
    columns and text columns alike, so a code such as ``P0001`` is read as a number code is."""
    found: list[Finding] = []
    for name in view.features:
        report = keys.key_report(view.typed, name)
        whole = report["unique"] and report["missing"] == 0 and len(view.raw) > 1
        if whole and not _fractional(view.typed[name]):
            found.append(
                make(
                    "key_candidates",
                    "key_candidate",
                    [name],
                    counts={"n_rows": len(view.raw)},
                    statistics={"row_sequence": report["row_sequence"]},
                    based_on=based_on,
                )
            )
    identifiers = view.of("identifier")
    measured = [*identifiers, *view.of(*MEASURED, "text")]
    candidates = units.unit_candidates(view.typed[measured], identifiers)
    for unit in candidates:
        found.append(
            make(
                "unit_candidates",
                "unit_candidate",
                [unit["column"]],
                counts={"n_units": unit["n_units"], "n_rows": unit["n_rows"]},
                statistics=_within_units(view, unit["column"]),
                based_on=based_on,
            )
        )
    taken = {*identifiers, *(u["column"] for u in candidates)}
    for unit in _unheld_units(view.typed[measured], taken):
        found.append(
            make(
                "unit_candidates",
                "unit_candidate",
                [unit.pop("column")],
                counts={"n_units": unit.pop("n_units"), "n_rows": unit.pop("n_rows")},
                statistics=unit,
                based_on=based_on,
            )
        )
    return found


def _unheld_units(frame: pd.DataFrame, taken: set[str]) -> list[dict[str, Any]]:
    """The columns that repeat as a unit does and that some other column is constant within, but
    fewer of them than ``units.unit_candidates`` asks: a school whose type varies inside a few of
    its schools, with only its region left constant. Each entry names the columns constant within
    every unit (``attributes_held``), how many the unit check needs (``attributes_needed``) and,
    for every other column, in how many units it varies (``units_varying``): the reason the unit
    check did not hold, for someone who knows the data to read."""
    if frame.empty:
        return []
    answers = np.column_stack([pd.factorize(frame[c])[0] for c in frame.columns]).astype(np.int32)
    found: list[dict[str, Any]] = []
    for place, name in enumerate(frame.columns):
        if name in taken:
            continue
        codes = answers[:, place]
        valid = codes >= 0
        n_valid = int(valid.sum())
        n_units = len(np.unique(codes[valid]))
        if n_units < 2 or n_units * 2 > n_valid:
            continue
        rows = np.flatnonzero(valid)
        constant = units._constant_within(codes, rows, answers)
        constant[place] = False
        held = [str(c) for c, kept in zip(frame.columns, constant, strict=True) if kept]
        if not held or len(held) >= units._MIN_SUPPORT:
            continue
        others = frame.loc[valid, [c for c in frame.columns if c != name and c not in held]]
        spread = others.groupby(codes[valid]).nunique()
        found.append(
            {
                "column": str(name),
                "n_units": n_units,
                "n_rows": n_valid,
                "attributes_held": held,
                "attributes_needed": units._MIN_SUPPORT,
                "units_varying": {str(c): int((spread[c] > 1).sum()) for c in spread.columns},
            }
        )
    return found


def unheld(finding: Finding) -> bool:
    """A unit candidate that did not hold the unit check (``_unheld_units``)."""
    return "attributes_held" in finding.statistics


def _within_units(view: View, unit: str) -> dict[str, float | int]:
    """How alike the rows of one unit are: the median, over the numeric measured columns, of each
    column's intraclass correlation by unit (``unit_icc``), on the rows that hold both. Near 0 the
    rows of a unit are as different as any two rows; near 1 a unit repeats one answer. Empty when
    no column can be read."""
    codes, _ = pd.factorize(view.typed[unit])
    held: list[float] = []
    for column in view.numeric:
        if column == unit:
            continue
        values = pd.to_numeric(view.typed[column], errors="coerce").to_numpy(dtype=float)
        keep = (codes >= 0) & np.isfinite(values)
        kept_codes = np.unique(codes[keep], return_inverse=True)[1]  # units with a value, 0..k-1
        n_units = int(kept_codes.max()) + 1 if kept_codes.size else 0
        if n_units < 2 or keep.sum() <= n_units:
            continue
        icc = intraclass([values[keep]], kept_codes, n_units)
        if icc is not None:
            held.append(icc)
    if not held:
        return {}
    return {"icc_median": round(float(np.median(held)), 3), "icc_columns": len(held)}


def _steady_units(findings: list[Finding]) -> list[Finding]:
    """The unit candidates whose values do not drift along the row order."""
    periods = {f.columns[0] for f in findings if f.kind == "drift" and len(f.columns) == 1}
    return [f for f in findings if f.kind == "unit_candidate" and f.columns[0] not in periods]


def real_units(findings: list[Finding]) -> list[Finding]:
    """The unit candidates that held the unit check and do not drift along the row order."""
    return [f for f in _steady_units(findings) if not unheld(f)]


def recommend(view: View, findings: list[Finding], p: Params) -> Recommendation:
    """The seal the table asks for. A time column whose dates may be read two ways is no
    recommendation until its meaning says which: it is named, with the question."""
    made = _recommend(view, findings, p)
    times = [c for c in [*view.having("time"), *view.of("datetime")] if _unsettled(view, c)]
    if not times or view.having("unit") or made.method == "by_time":
        return made
    why = (
        f"{times[0]} may order the rows in time, but its dates {_unsettled(view, times[0])}: "
        "record in its meaning whether the day or the month comes first (dd/mm/yyyy), and a seal "
        f"by time can be made. Until then: {made.reason}"
    )
    return replace(made, reason=why)


def _unsettled(view: View, column: str) -> str | None:
    return unsure_dates(view.raw[column], view.day_first.get(column))


def _recommend(view: View, findings: list[Finding], p: Params) -> Recommendation:
    units = view.having("unit")
    if units:
        why = f"{', '.join(units)} names the unit of each row: whole units stay on one side"
        return Recommendation("by_group", p.seal_fraction, units, why)
    times = [t for t in view.having("time") if orderable(view.raw[t]) and not _unsettled(view, t)]
    if times:
        why = f"{times[0]} is the time of each row: the latest times stay aside"
        return Recommendation("by_time", p.seal_fraction, [times[0]], why)
    dates = [d for d in view.of("datetime") if orderable(view.raw[d]) and not _unsettled(view, d)]
    drifting = [f for f in findings if f.kind == "drift" and len(f.columns) == 1]
    unit_hits = real_units(findings)
    repeated = [f for f in findings if f.kind == "repeated_configuration"]
    if dates:
        why = f"rows carry times in {dates[0]}: the latest times stay aside"
        return Recommendation("by_time", p.seal_fraction, [dates[0]], why)
    if unit_hits:
        unit = unit_hits[0]
        why = f"rows repeat units of {unit.columns[0]}: whole units stay on one side"
        return Recommendation("by_group", p.seal_fraction, list(unit.columns), why, [unit.id])
    unheld_units = [f for f in _steady_units(findings) if unheld(f)]
    if repeated and unheld_units:
        # a repeated configuration is evidence of a unit only when no column may name one
        return _asking(_recommend_rest(view, drifting, p), unheld_units)
    if repeated:
        best = repeated[0]
        group = list(best.statistics["configuration_columns"])
        why = f"the same configuration is measured at several {best.statistics['varies']}"
        return Recommendation("by_group", p.seal_fraction, group, why, [best.id])
    return _recommend_rest(view, drifting, p)


def _recommend_rest(view: View, drifting: list[Finding], p: Params) -> Recommendation:
    n = len(view.raw)
    if n < p.small_n:
        why = f"{n} rows are too few to keep a confirmation part: the study stays exploratory"
        return Recommendation("none", 0.0, [], why)
    if len(drifting) >= p.drift_min_columns:
        why = f"{len(drifting)} measured columns drift along the row order: the last rows go aside"
        return Recommendation("tail_by_order", p.seal_fraction, [], why, [f.id for f in drifting])
    return Recommendation("random", p.seal_fraction, [], "no order and no repeated unit found")


def _asking(rest: Recommendation, unheld_units: list[Finding]) -> Recommendation:
    """``rest`` with the unit candidates that did not hold named: whether one names the unit is a
    question for whoever declares the role ``unit``, never a split by a repeated configuration."""
    parts = []
    for f in unheld_units:
        s = f.statistics
        held = ", ".join(s["attributes_held"])
        parts.append(
            f"{f.columns[0]} may name the unit, but only {held} is constant within it "
            f"({s['attributes_needed']} needed)"
        )
    why = "; ".join(parts) + "; declare the unit to seal by it. Until then: " + rest.reason
    return replace(rest, reason=why, based_on=[*rest.based_on, *(f.id for f in unheld_units)])


def profile(
    ingested: Ingested,
    outcome: Outcomes = None,
    p: Params | None = None,
    roles: dict[str, str] | None = None,
    day_first: dict[str, bool] | None = None,
) -> Profile:
    """``roles``: the role of each column someone gave (``dictionary.roles_of``); ``day_first``:
    how its dates are written, where its meaning says it (``reads.date_orders_of``).
    ``outcome``: the outcome, or every column declared one, the outcome the checks follow
    first."""
    p = p or Params()
    protected = protected_of(outcome)
    absent = [o for o in protected if o not in ingested.frame.columns]
    if absent:
        raise KeyError(f"no column {absent[0]}")
    full = replace(
        _full_view(ingested, protected, p.max_levels, roles), day_first=dict(day_first or {})
    )
    view = full.without(protected[1:])
    based_on = [ingested.version.id]
    columns = columns_of(full, ingested.version.id)
    findings = [
        *_keys_and_units(view, based_on),
        *_drift(view, p, based_on),
        *repeated_configuration(view, p, based_on),
    ]
    units_found = view.having("unit") or [f.columns[0] for f in real_units(findings)]
    return Profile(view, columns, findings, recommend(view, findings, p), units_found)
