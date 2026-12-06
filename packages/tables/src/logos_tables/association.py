"""An exposure-wide association scan: the outcome fitted on each candidate exposure with one fixed
adjustment, as in an environment-wide association study (Patel, Bhattacharya and Butte 2010).

Each test is least squares of one numeric outcome on one exposure and the covariates of that
outcome, less the exposure itself. The covariance is HC3 for independent rows and, when ``cluster``
names a column, clustered by its units with the small-sample factor of Cameron and Miller (2015).
A numeric exposure gives a coefficient whose p value is two-sided from a t distribution with the
residual degrees of freedom (independent rows) or the units - 1 (clustered). An exposure of labels
gives the indicators of its levels but the first and one Wald test of all of them, its p from an F
distribution with the levels - 1 and the same denominator degrees of freedom (as the ``f_test`` of
statsmodels with ``use_t``). A test that cannot be fitted is skipped and counted, never guessed."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats


@dataclass(frozen=True)
class Test:
    """One fitted association. An exposure of labels has no estimate and no standard error: its
    test is the Wald statistic of all its levels at once."""

    exposure: str
    outcome: str
    estimate: float | None
    se: float | None
    p_value: float
    n: int
    #: A numeric exposure: |estimate| in standard deviations of the outcome (and of the exposure
    #: when it has more than two values). An exposure of labels: Cohen's f of its levels, from
    #: the share of the remaining variance they explain.
    effect: float
    levels: int | None = None  # an exposure of labels: how many levels the complete rows hold
    statistic: float | None = None  # an exposure of labels: the Wald F


def _numeric(series: pd.Series) -> np.ndarray | None:
    """The values as floats (missing as NaN), or None when the column holds no numbers."""
    if pd.api.types.is_bool_dtype(series):
        return series.astype(float).to_numpy()
    if pd.api.types.is_numeric_dtype(series):
        return series.to_numpy(dtype=float)
    return None


def _adjustment(frame: pd.DataFrame, names: list[str]) -> dict[str, np.ndarray]:
    """The design columns of each covariate: its numbers, or the indicators of its levels but the
    first. A row where the covariate is missing is NaN in every column."""
    found: dict[str, np.ndarray] = {}
    for name in names:
        series = frame[name]
        values = _numeric(series)
        if values is not None:
            found[name] = values[:, None]
            continue
        dummies = pd.get_dummies(series, drop_first=True, dtype=float)
        block = dummies.to_numpy(copy=True)
        block[series.isna().to_numpy()] = np.nan
        found[name] = block
    return found


def _sandwich(
    x: np.ndarray, y: np.ndarray, units: np.ndarray | None, tested: int
) -> tuple[np.ndarray, np.ndarray, int, float] | None:
    """The coefficients of columns 1 to ``tested`` of ``x``, their robust covariance, its degrees
    of freedom and the residual sum of squares; None when ``x`` is not of full rank or there are
    fewer than two units."""
    rows, columns = x.shape
    if np.linalg.matrix_rank(x) < columns or rows <= columns:
        return None
    q, r = np.linalg.qr(x)
    projected = q.T @ y
    beta = np.linalg.solve(r, projected)
    residual = y - q @ projected
    # X (X'X)^-1 restricted to the tested columns: each row's weight in their coefficients
    pivot = np.zeros((columns, tested))
    pivot[1 : tested + 1] = np.eye(tested)
    weights = q @ np.linalg.solve(r.T, pivot)
    if units is None:
        leverage = np.minimum((q**2).sum(axis=1), 1 - 1e-9)
        scores = weights * (residual / (1 - leverage))[:, None]
        df = rows - columns
        scale = 1.0
    else:
        count = int(units.max()) + 1
        if count < 2:
            return None
        scores = np.zeros((count, tested))
        np.add.at(scores, units, weights * residual[:, None])
        scale = count / (count - 1) * (rows - 1) / (rows - columns)
        df = count - 1
    covariance = scale * scores.T @ scores
    return beta[1 : tested + 1], covariance, df, float(residual @ residual)


def _fit(x: np.ndarray, y: np.ndarray, units: np.ndarray | None) -> tuple[float, float, int] | None:
    """The coefficient of column 1 of ``x``, its standard error and degrees of freedom; None when
    ``x`` is not of full rank or the standard error is zero."""
    found = _sandwich(x, y, units, 1)
    if found is None:
        return None
    beta, covariance, df, _ = found
    se = float(np.sqrt(covariance[0, 0]))
    if not math.isfinite(se) or se <= 0:
        return None
    return float(beta[0]), se, df


def _wald(
    x: np.ndarray, y: np.ndarray, units: np.ndarray | None, tested: int
) -> tuple[float, float, float] | None:
    """The Wald F of columns 1 to ``tested`` of ``x`` together, its p and Cohen's f of the block;
    None when the fit or the covariance of the block cannot be read."""
    found = _sandwich(x, y, units, tested)
    if found is None:
        return None
    beta, covariance, df, full = found
    try:
        statistic = float(beta @ np.linalg.solve(covariance, beta)) / tested
    except np.linalg.LinAlgError:
        return None
    if not math.isfinite(statistic) or statistic < 0:
        return None
    rest = np.delete(x, np.s_[1 : tested + 1], axis=1)
    reduced = y - rest @ np.linalg.lstsq(rest, y, rcond=None)[0]
    without = float(reduced @ reduced)
    share = (without - full) / without if without > 0 else 0.0
    effect = math.sqrt(share / (1 - share)) if 0 <= share < 1 else 0.0
    return statistic, float(stats.f.sf(statistic, tested, df)), effect


def association_scan(
    frame: pd.DataFrame,
    *,
    outcomes: list[str],
    exposures: list[str],
    adjust: dict[str, list[str]],
    cluster: str | None,
    min_rows: int,
    min_cell: int,
    max_levels: int = 10,
) -> tuple[list[Test], int]:
    """The fitted tests and the number of tests skipped. A pair is skipped when a column is
    missing, the outcome is not numeric, the outcome or the exposure does not vary, fewer than
    ``min_rows`` rows are complete, an exposure of two values or a level of an exposure of labels
    has fewer than ``min_cell`` rows, an exposure of labels has more than ``max_levels`` levels, or
    the design is not of full rank."""
    tests: list[Test] = []
    skipped = 0
    for outcome in outcomes:
        y_all = _numeric(frame[outcome]) if outcome in frame.columns else None
        if y_all is None:
            skipped += sum(e != outcome for e in exposures)
            continue
        names = [c for c in dict.fromkeys(adjust.get(outcome, [])) if c in frame.columns]
        blocks = _adjustment(frame, [c for c in names if c != outcome])
        for exposure in exposures:
            if exposure == outcome:
                continue  # an outcome is not its own exposure: there is no test to skip
            if exposure not in frame.columns:
                skipped += 1
                continue
            x_all = _numeric(frame[exposure])
            if x_all is None:
                labelled = _labels_test(
                    frame,
                    (exposure, outcome),
                    y_all,
                    [blocks[c] for c in blocks if c != exposure],
                    cluster,
                    (min_rows, min_cell, max_levels),
                )
                if labelled is None:
                    skipped += 1
                else:
                    tests.append(labelled)
                continue
            used = [blocks[c] for c in blocks if c != exposure]
            columns = [y_all, x_all, *(b[:, k] for b in used for k in range(b.shape[1]))]
            if cluster is not None and cluster in frame.columns:
                units_all, _ = pd.factorize(frame[cluster])
                columns.append(np.where(units_all < 0, np.nan, units_all).astype(float))
            complete = ~np.isnan(np.column_stack(columns)).any(axis=1)
            rows = int(complete.sum())
            y, x = y_all[complete], x_all[complete]
            levels = np.unique(x)
            arms_short = (
                len(levels) == 2
                and min(int((x == levels[0]).sum()), int((x == levels[1]).sum())) < min_cell
            )
            if rows < min_rows or len(levels) < 2 or np.ptp(y) == 0 or arms_short:
                skipped += 1
                continue
            design = [np.ones(rows), x]
            for b in used:
                # an indicator with no row in the complete cases adds nothing
                design += [b[complete][:, k] for k in range(b.shape[1]) if b[complete][:, k].any()]
            units = None
            if cluster is not None and cluster in frame.columns:
                units, _ = pd.factorize(units_all[complete])
            fitted = _fit(np.column_stack(design), y, units)
            if fitted is None:
                skipped += 1
                continue
            estimate, se, df = fitted
            spread = float(np.std(y, ddof=1))
            scale = float(np.std(x, ddof=1)) if len(levels) > 2 else 1.0
            tests.append(
                Test(
                    exposure,
                    outcome,
                    estimate,
                    se,
                    float(2 * stats.t.sf(abs(estimate / se), df)),
                    rows,
                    abs(estimate) * scale / spread,
                )
            )
    return tests, skipped


def _labels_test(
    frame: pd.DataFrame,
    pair: tuple[str, str],
    y_all: np.ndarray,
    used: list[np.ndarray],
    cluster: str | None,
    limits: tuple[int, int, int],
) -> Test | None:
    """The Wald test of an exposure of labels, ``pair`` being the exposure and the outcome: the
    indicators of its levels but the first (in sorted order among the complete rows) with the same
    adjustment. ``limits`` are ``min_rows``, ``min_cell`` and ``max_levels``. None when skipped."""
    exposure, outcome = pair
    min_rows, min_cell, max_levels = limits
    labels = frame[exposure]
    columns = [y_all, np.where(labels.isna().to_numpy(), np.nan, 0.0)]
    columns += [b[:, k] for b in used for k in range(b.shape[1])]
    units_all = None
    if cluster is not None and cluster in frame.columns:
        units_all, _ = pd.factorize(frame[cluster])
        columns.append(np.where(units_all < 0, np.nan, units_all).astype(float))
    complete = ~np.isnan(np.column_stack(columns)).any(axis=1)
    rows = int(complete.sum())
    kept = labels[complete].astype(str)
    counts = kept.value_counts()
    y = y_all[complete]
    short = len(counts) and int(counts.min()) < min_cell
    if rows < min_rows or not 2 <= len(counts) <= max_levels or short or np.ptp(y) == 0:
        return None
    levels = pd.Categorical(kept, categories=sorted(counts.index))
    indicators = pd.get_dummies(levels, drop_first=True, dtype=float).to_numpy()
    tested = indicators.shape[1]
    design = [np.ones(rows), *indicators.T]
    for b in used:
        design += [b[complete][:, k] for k in range(b.shape[1]) if b[complete][:, k].any()]
    units = pd.factorize(units_all[complete])[0] if units_all is not None else None
    found = _wald(np.column_stack(design), y, units, tested)
    if found is None:
        return None
    statistic, p_value, effect = found
    return Test(
        exposure,
        outcome,
        None,
        None,
        p_value,
        rows,
        effect,
        levels=len(counts),
        statistic=statistic,
    )
