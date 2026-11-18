"""The subgroup scan. Does the effect of the exposure differ between the levels of a
modifier? The scan keeps what it tried, how large the strongest interaction is and how large it
gets when the outcome carries no signal, so that a finding is read against its noise bar. When the
data card names a survey design, the cells are estimated with it and the scan has no noise bar."""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd
from logos_analysis.program import prepare, significant
from logos_analysis.registry import Analysis, NotComputedError
from logos_analysis.registry.contract import differs_in_outcome_units, having
from logos_analysis.registry.survey import linear_coefficient
from logos_contract.artifacts import (
    AnalysisFamily,
    DataCard,
    IndexedExperiment,
    ProjectViews,
    Summary,
    Variable,
)
from logos_contract.artifacts.dataset import NUMERIC_MEASURES
from logos_contract.handoff import DatasetSnapshot
from logos_contract.handoff_dataset import NO_TIMELINE, TIME_TIERS, Timeline
from logos_tables.profiling import repeated_units

PROCEDURE = "subgroup_scan"
#: The families the scan fits as a linear model: the contract families whose estimate is a
#: difference in outcome units, plus mean_difference.
LINEAR_FAMILIES = (*sorted(having(differs_in_outcome_units)), AnalysisFamily.mean_difference)
NOISE_QUANTILE = 0.95
NO_BAR_UNDER_DESIGN = (
    "the data card names a survey design. A permutation of the outcome does not follow the "
    "weights, the clusters and the strata, so it gives no valid noise bar: this scan has none and "
    "gives no candidate. Its cells are estimated with the design"
)
_FULL_RANK = 1e-9


def prior_tests(views: ProjectViews | None, procedure: str, rows: str | None) -> int:
    """How many times earlier runs of the project tried ``procedure`` on the snapshot of this run
    and on ``rows`` (the split digest of the lock), from the project views the Platform sent. 0 for
    a first run, for a run without views and for a run whose snapshot is not known."""
    if views is None or views.snapshot_sha256 is None:
        return 0
    return sum(
        t.count
        for t in views.tried
        if t.procedure == procedure
        and t.snapshot_sha256 == views.snapshot_sha256
        and t.rows == rows
    )


def prior_procedures(views: ProjectViews | None, procedure: str, rows: str | None) -> int:
    """How many procedures (each screen or scan once, whatever its number of tests) earlier work
    of the project ran as ``procedure`` on the snapshot of this run and on ``rows``. 0 when
    there are no views or the snapshot is not known."""
    if views is None or views.snapshot_sha256 is None:
        return 0
    return sum(
        t.procedures
        for t in views.tried
        if t.procedure == procedure
        and t.snapshot_sha256 == views.snapshot_sha256
        and t.rows == rows
    )


def bar_quantile(prior_scans: int) -> float:
    """The quantile of the noise bar. A first scan keeps ``NOISE_QUANTILE``. Each scan that earlier
    runs made on the same snapshot and rows is one more test of the same null, so the level is
    shared among them (Bonferroni): the bar is the ``1 - (1 - NOISE_QUANTILE) / (1 + prior_scans)``
    quantile."""
    if prior_scans <= 0:
        return NOISE_QUANTILE
    return 1.0 - (1.0 - NOISE_QUANTILE) / (1 + prior_scans)


_KEPT_FRAMES = 8
# The tables whose unit column was looked for (kept, so that an id is not reused) and the answer.
_unit_columns: dict[int, tuple[pd.DataFrame, str | None]] = {}


def _remember(frame: pd.DataFrame, name: str | None) -> None:
    while len(_unit_columns) >= _KEPT_FRAMES:
        _unit_columns.pop(next(iter(_unit_columns)))
    _unit_columns[id(frame)] = (frame, name)


def declare_unit_column(frame: pd.DataFrame, name: str | None) -> None:
    """Record that ``name`` is the unit column of ``frame`` (None: no column), as the snapshot
    says, so that the clustered fit, the scan and the unit-level permutation use that column."""
    _remember(frame, name)


def unit_column(frame: pd.DataFrame) -> str | None:
    """The column that names the units of a table whose rows repeat them, or None.

    The columns are described as the dataset stage describes them and ``repeated_units`` names
    those that look like an id and repeat. The coarsest one (fewest units) is the cluster."""
    kept = _unit_columns.get(id(frame))
    if kept is not None and kept[0] is frame:
        return kept[1]
    variables = [
        Variable(
            name=str(name),
            position=position,
            type="string",
            measure="nominal",
            measure_source="code",
            summary=Summary(
                n_valid=int(column.notna().sum()),
                n_missing=int(column.isna().sum()),
                n_distinct=int(column.nunique()),
            ),
        )
        for position, (name, column) in enumerate(frame.items())
    ]
    found = repeated_units(variables)
    name = str(min(found, key=lambda u: int(u["n_units"]))["column"]) if found else None
    _remember(frame, name)
    return name


def unit_codes(frame: pd.DataFrame, index: pd.Index) -> tuple[str, np.ndarray] | None:
    """The unit column of ``frame`` and, for the rows ``index``, the number of each unit (0 up to
    the units - 1; a row without a unit is a unit of its own). None when the table has no unit
    column or no unit repeats among these rows."""
    name = unit_column(frame)
    if name is None:
        return None
    codes, _ = pd.factorize(frame[name].loc[index])
    missing = codes < 0
    top = int(codes.max()) + 1 if len(codes) else 0
    codes = np.where(missing, top + np.cumsum(missing) - 1, codes)
    if len(np.unique(codes)) == len(codes):
        return None
    return name, codes


def unit_order(units: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Row positions that move whole units: the rows of a unit are replaced by the rows of another
    unit of the same size, in their order (the block permutation of the R package ``permute``,
    whole plots within groups of equal plots). A unit whose size no other unit has stays."""
    order = np.arange(len(units))
    sequence = np.argsort(units, kind="stable")
    sizes = np.bincount(units)
    starts = np.cumsum(sizes) - sizes
    for size in np.unique(sizes):
        members = np.flatnonzero(sizes == size)
        if len(members) < 2:
            continue
        rows = sequence[starts[members][:, None] + np.arange(size)]
        order[rows] = rows[rng.permutation(len(members))]
    return order


def movable_share(units: np.ndarray) -> float:
    """The share of rows that sit in a unit of which another unit has the same size."""
    sizes = np.bincount(units)
    counts = np.bincount(sizes)
    return float(sizes[counts[sizes] > 1].sum() / len(units))


@dataclasses.dataclass(frozen=True)
class Cell:
    """One modifier level: the fitted interaction of the exposure with it."""

    modifier: str
    level: str
    n: int
    estimate: float
    z: float
    df: int


class Fit:
    """The least-squares fit of one level's model, for any outcome vector on the same rows.

    Rows are independent unless ``units`` numbers the unit of each row (0 up to the units - 1):
    the standard error is then clustered by unit and ``df`` is the units - 1."""

    def __init__(self, x: np.ndarray, column: int, units: np.ndarray | None = None) -> None:
        self.q, self.r = np.linalg.qr(x)
        self.leverage = np.minimum((self.q**2).sum(axis=1), 1 - 1e-9)
        pivot = np.zeros(x.shape[1])
        pivot[column] = 1.0
        # X (X'X)^-1 e_k, so that the sandwich variance of coefficient k is a sum of squares
        self.direction = self.q @ np.linalg.solve(self.r.T, pivot)
        self.column = column
        self.units = units
        if units is None:
            self.df = x.shape[0] - x.shape[1]
            self.scale = 1.0
        else:
            count = int(units.max()) + 1
            self.df = count - 1
            # the small-sample factor of Cameron and Miller (2015), as statsmodels applies it
            self.scale = count / max(count - 1, 1) * (x.shape[0] - 1) / (x.shape[0] - x.shape[1])

    def _fit(self, y: np.ndarray) -> tuple[float, float]:
        """The coefficient of the interaction and its standard error: HC3 for independent rows,
        clustered by unit for rows of repeated units."""
        projected = self.q.T @ y
        beta = np.linalg.solve(self.r, projected)
        residual = y - self.q @ projected
        if self.units is None:
            weight = residual / (1 - self.leverage)
            se = float(np.sqrt(np.sum((self.direction * weight) ** 2)))
        else:
            totals = np.bincount(self.units, weights=self.direction * residual)
            se = float(np.sqrt(self.scale * np.sum(totals**2)))
        return float(beta[self.column]), se

    def interaction(self, y: np.ndarray) -> tuple[float, float]:
        """The coefficient of the interaction and its z: HC3 standard errors for independent
        rows, standard errors clustered by unit for rows of repeated units."""
        coefficient, se = self._fit(y)
        return coefficient, (coefficient / se if se > 0 else 0.0)

    def permuted_z(self, y: np.ndarray) -> float | None:
        """The z of the interaction for an outcome vector, or None when the fit gives no z: a
        standard error of zero, a value that is not finite, or a matrix that cannot be solved."""
        try:
            coefficient, se = self._fit(y)
        except np.linalg.LinAlgError:
            return None
        z = coefficient / se if se > 0 else math.nan
        return z if math.isfinite(z) else None


@dataclasses.dataclass(frozen=True)
class Scan:
    """The cells of one modifier with the fits behind them, the outcome and the rows analysed.
    ``units`` numbers the unit of each row and ``unit_column`` names its column when units repeat;
    both are None for independent rows. ``designed`` is true when the cells are estimated with the
    survey design of the card: they have no ``fits``, as no permutation follows a design."""

    cells: list[Cell]
    fits: list[Fit]
    outcome: np.ndarray
    rows: int
    units: np.ndarray | None = None
    unit_column: str | None = None
    designed: bool = False


def _exposure_codes(analysis: Analysis) -> np.ndarray | None:
    row = analysis.row
    exposure = analysis.frame[row.exposure[0]]
    if pd.api.types.is_numeric_dtype(exposure):
        return exposure.to_numpy(dtype=float)
    if row.reference_level is None or row.reference_level not in set(exposure):
        return None
    return (exposure != row.reference_level).to_numpy(dtype=float)


def _covariates(analysis: Analysis, skip: str) -> np.ndarray:
    parts = []
    for name in analysis.row.covariates:
        if name == skip:
            continue
        column = analysis.frame[name]
        if pd.api.types.is_numeric_dtype(column):
            parts.append(column.to_numpy(dtype=float)[:, None])
        else:
            parts.append(pd.get_dummies(column, drop_first=True, dtype=float).to_numpy())
    return np.hstack(parts) if parts else np.empty((len(analysis.frame), 0))


_AXIS_WORDS = {
    "before": "is fixed or earlier than any exposure",
    "concurrent": "may have been changed by an exposure",
    "after": "is later than, or derived from, an outcome",
}


def snapshot_order(snapshot: DatasetSnapshot) -> dict[str, tuple[str, str]]:
    """Each column the timeline places on a tier, with that tier and the status of the placement
    (``confirmed`` or ``proposed``). A column with no tier is left out, and so is every column of
    a snapshot without a timeline. A proposed tier may only bar a column, never let one in."""
    timeline = snapshot.timeline or NO_TIMELINE
    return {
        column: (str(claim.value), str(claim.status))
        for column, claim in timeline.columns.items()
        if claim.status in ("confirmed", "proposed") and claim.value in TIME_TIERS
    }


def _axis(
    program: IndexedExperiment, timeline: Timeline, names: list[str]
) -> tuple[str, str] | None:
    """Where ``names`` stand on the time axis, with the status of that placement: the latest tier
    of the columns the timeline holds among them and the columns that the program's transforms
    made them from. A tier later than the first bars on a proposal as on a confirmation, so the
    latest such tier comes first, ``proposed`` when no confirmed claim reaches it. Otherwise the
    first tier holds only when every one of those columns is confirmed on it. None when the
    timeline has none of them or one has no confirmed tier."""
    found = set(names)
    for transform in program.transforms:
        if transform.into in found:
            found |= set(transform.variables)
    claims = {n: timeline.columns[n] for n in found if n in timeline.columns}
    late = [
        c
        for c in claims.values()
        if c.status in ("confirmed", "proposed")
        and c.value in TIME_TIERS
        and c.value != TIME_TIERS[0]
    ]
    if late:
        tier = max((str(c.value) for c in late), key=TIME_TIERS.index)
        sure = any(c.status == "confirmed" and c.value == tier for c in late)
        return tier, "confirmed" if sure else "proposed"
    if not claims or any(
        c.status != "confirmed" or c.value not in TIME_TIERS for c in claims.values()
    ):
        return None
    latest = next(n for n in claims if not any(timeline.precedes(n, other) for other in claims))
    return str(claims[latest].value), "confirmed"


def modifier_timing(
    program: IndexedExperiment,
    timeline: Timeline,
    modifier: str,
    answers: Mapping[str, str] | None = None,
) -> tuple[str, str]:
    """When the modifier stands against the exposure, and the words that say why.

    The researcher's own answer for the column at the design stage (``answers``, the plan's
    ``timing_answers``) comes first: the order is theirs to say.

    The dictionary says of each column whether an exposure could have changed it. The timing is
    ``before`` when a confirmed claim says no exposure could have changed the modifier, ``after``
    when a confirmed or a proposed claim says an exposure may have changed it or it comes from an
    outcome, and ``unknown`` when the modifier has no axis."""
    word = (answers or {}).get(modifier)
    if word == "before":
        return "before", f"the researcher said {modifier} came before the exposure"
    if word == "changed":
        return "after", f"the researcher said the exposure could have changed {modifier}"
    found = _axis(program, timeline, [modifier])
    if found is None:
        return "unknown", "the dictionary gives no time axis for the modifier"
    on, status = found
    verb = "says" if status == "confirmed" else "proposes, and nobody has confirmed, that"
    said = f"the dictionary {verb} {modifier} {_AXIS_WORDS[on]}"
    return ("before" if on == "before" else "after"), said


def _refusal(
    program: IndexedExperiment,
    card: DataCard,
    modifiers: list[str],
    timeline: Timeline,
    answers: Mapping[str, str] | None = None,
) -> str | None:
    if program.family not in LINEAR_FAMILIES:
        family = program.family.value if program.family else "none"
        return (
            f"the scan fits a linear model; the program {program.experiment_id} uses the "
            f"family {family}"
        )
    barred = {
        **dict.fromkeys(program.exposure, "the exposure"),
        **dict.fromkeys(program.outcome, "the outcome"),
        **dict.fromkeys((f.variable for f in program.population), "a population filter column"),
    }
    for name in modifiers:
        if name in barred:
            return f"the modifier {name} is {barred[name]} of {program.experiment_id}"
        described = card.variable(name)
        if described is None:
            return f"the modifier {name} is not a variable of the card"
        if described.measure in NUMERIC_MEASURES:
            return f"the modifier {name} is a number; it has no levels to compare"
        timing, said = modifier_timing(program, timeline, name, answers)
        if timing == "after":
            return (
                f"the modifier {name} is measured after the exposure ({said}): the exposure may "
                "have changed it, so its interaction is not a modification of the exposure's "
                "effect"
            )
    return None


def interaction_scan(
    program: IndexedExperiment,
    card: DataCard,
    frame: pd.DataFrame,
    keep: np.ndarray,
    modifier: str,
    min_cell: int,
    seed: int,
) -> Scan:
    """The exposure-by-level interaction of every level of ``modifier`` that has at least
    ``min_cell`` rows in each exposure arm, on the complete cases of the program and the modifier.
    A program that does not compute on the rows gives no cell. When the card names a survey design
    the cells are weighted fits with the design's linearized standard errors and degrees of
    freedom, on a design that keeps every row of the table (the part and the complete cases are
    subsets of it). Otherwise, when the table repeats a unit (``unit_column``), the standard errors
    are clustered by unit."""
    widened = program.model_copy(
        update={"covariates": list(dict.fromkeys([*program.covariates, modifier]))}
    )
    analysis = prepare(widened, card, frame, seed, keep)
    if isinstance(analysis, str):
        return Scan([], [], np.empty(0), 0)
    rows = len(analysis.frame)
    codes = _exposure_codes(analysis)
    outcome = analysis.frame[program.outcome[0]]
    if codes is None or not pd.api.types.is_numeric_dtype(outcome):
        return Scan([], [], np.empty(0), rows)
    designed = analysis.design is not None
    repeated = None if designed else unit_codes(frame, analysis.frame.index)
    units = None if repeated is None else repeated[1]
    unit_name = None if repeated is None else repeated[0]
    if units is not None and units.max() < 1:
        return Scan([], [], np.empty(0), rows, units, unit_name)
    y = outcome.to_numpy(dtype=float)
    binary = set(np.unique(codes)) <= {0.0, 1.0}
    others = _covariates(analysis, modifier)
    levels = analysis.frame[modifier].astype(str)
    cells: list[Cell] = []
    fits: list[Fit] = []
    names = sorted(levels.unique())
    for level in names:
        inside = (levels == level).to_numpy()
        if binary:
            arms = min(int((inside & (codes == 1)).sum()), int((inside & (codes == 0)).sum()))
        else:
            arms = int(inside.sum())
        if arms < min_cell:
            continue
        indicator = inside.astype(float)
        # the other levels keep their own mean: a modifier that is a common cause of the exposure
        # and the outcome would otherwise leave the pooled slope confounded, and the difference
        # from the slope inside one level would read as an interaction
        rest = [(levels == other).to_numpy(dtype=float) for other in names if other != level][1:]
        x = np.column_stack([np.ones(rows), codes, indicator, codes * indicator, others, *rest])
        try:
            if np.abs(np.diag(np.linalg.qr(x, mode="r"))).min() < _FULL_RANK:
                continue
            if analysis.design is not None:
                estimate, se, df = linear_coefficient(x, y, analysis.design, 3)
                z = estimate / se if se > 0 else 0.0
            else:
                fit = Fit(x, 3, units)
                estimate, z = fit.interaction(y)
                df = fit.df
                fits.append(fit)
        except (np.linalg.LinAlgError, NotComputedError):
            continue
        cells.append(Cell(modifier, level, int(inside.sum()), estimate, z, df))
    return Scan(cells, fits, y, rows, units, unit_name, designed)


def subgroup_scan(
    program: IndexedExperiment,
    card: DataCard,
    frame: pd.DataFrame,
    keep: np.ndarray,
    modifiers: list[str],
    min_cell: int,
    permutations: int,
    seed: int,
    *,
    max_failed_share: float,
    timeline: Timeline = NO_TIMELINE,
    prior_scans: int = 0,
    timing_answers: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """The tried-ledger entry of a subgroup scan over ``modifiers`` on the rows ``keep`` selects.

    Signal is the largest absolute z of an exposure-by-level interaction. The noise bar is the
    95th percentile of that largest value over ``permutations`` permutations of the outcome. The
    scan is a surprise when the signal exceeds the bar. When the card names a survey design, z
    uses the design's linearized standard error, there is no permutation and no noise bar, the
    scan is no surprise and ``gaps`` says why. Otherwise, when the table repeats a unit, z uses
    standard errors clustered by unit and a permutation moves whole units of the same size;
    ``units`` then names the column, the units and the share of rows that can move. A program
    of another family, or a modifier that is the exposure, the outcome, a population filter
    column, a number, not in the card or measured after the exposure (``timeline``, the confirmed
    tier of each column) gives ``{"refused": reason}``. The entry's ``timing`` gives each
    modifier's time against the exposure: ``before``, ``at`` or ``unknown``.

    A permuted fit that gives no z is counted apart in ``permutation_fits`` and adds nothing to
    the noise bar. When their share of all permuted fits is above ``max_failed_share``, the bar
    is not trusted: the scan is no surprise and ``gaps`` says so.

    ``prior_scans`` is the count of scans that earlier runs made on the same snapshot and rows
    (``prior_tests`` of the project views). The bar is read at ``bar_quantile(prior_scans)``, and
    the entry then names the count and the quantile. A scan with no earlier scan has the bar and
    the entry it always had."""
    reason = _refusal(program, card, modifiers, timeline, timing_answers)
    if reason is not None:
        return {"refused": reason}
    entry: dict[str, Any] = {
        "procedure": PROCEDURE,
        "arguments": {
            "hypothesis_id": program.hypothesis_ids[0],
            "modifiers": list(modifiers),
            "min_cell": min_cell,
            "permutations": permutations,
            "seed": seed,
        },
        "timing": {m: modifier_timing(program, timeline, m, timing_answers)[0] for m in modifiers},
        "rows_used": 0,
        "levels_tried": 0,
        "signal": None,
        "noise_bar": None,
        "surprise": False,
        "best_cell": None,
    }
    scans = [interaction_scan(program, card, frame, keep, m, min_cell, seed) for m in modifiers]
    entry["rows_used"] = max((s.rows for s in scans), default=0)
    cells = [c for s in scans for c in s.cells]
    entry["levels_tried"] = len(cells)
    repeated = next((s for s in scans if s.units is not None), None)
    if repeated is not None and repeated.units is not None:
        entry["units"] = {
            "column": repeated.unit_column,
            "n_units": int(repeated.units.max()) + 1,
            "movable_share": significant(movable_share(repeated.units)),
        }
    if not cells:
        entry["note"] = "no modifier level has min_cell rows in each exposure arm"
        return entry
    best = max(cells, key=lambda c: abs(c.z))
    entry["signal"] = significant(abs(best.z))
    entry["best_cell"] = {
        "modifier": best.modifier,
        "level": best.level,
        "n": best.n,
        "interaction": significant(best.estimate),
        "z": significant(best.z),
    }
    if any(s.designed for s in scans):
        entry["gaps"] = [NO_BAR_UNDER_DESIGN]
        return entry
    rng = np.random.default_rng(seed)
    peaks = []
    fitted = failed = 0
    for _ in range(permutations):
        peak = 0.0
        for scan in scans:
            if scan.cells:
                shuffled = (
                    rng.permutation(scan.outcome)
                    if scan.units is None
                    else scan.outcome[unit_order(scan.units, rng)]
                )
                for fit in scan.fits:
                    z = fit.permuted_z(shuffled)
                    fitted += 1
                    if z is None:
                        failed += 1
                    else:
                        peak = max(peak, abs(z))
        peaks.append(peak)
    failed_share = failed / fitted if fitted else 0.0
    entry["permutation_fits"] = {
        "failed": failed,
        "of": fitted,
        "share": significant(failed_share),
    }
    untrusted = failed_share > max_failed_share
    if untrusted:
        entry["gaps"] = [
            f"{failed} of {fitted} permuted fits gave no z, more than the {max_failed_share:.0%} "
            "the settings allow: the noise bar is not trusted, so this scan gives no candidate"
        ]
    bar = float(np.quantile(peaks, bar_quantile(prior_scans))) if peaks else None
    if prior_scans > 0:
        entry["prior_scans"] = prior_scans
        entry["bar_quantile"] = significant(bar_quantile(prior_scans))
    entry |= {
        "noise_bar": None if bar is None else significant(bar),
        "surprise": bar is not None and not untrusted and abs(best.z) > bar,
    }
    return entry
