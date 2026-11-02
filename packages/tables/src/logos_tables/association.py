"""An exposure-wide association scan: the outcome fitted on each candidate exposure with one fixed
adjustment, as in an environment-wide association study (Patel, Bhattacharya and Butte 2010).

Each test is least squares of one numeric outcome on one numeric exposure and the covariates of
that outcome, less the exposure itself. The standard error is HC3 for independent rows and, when
``cluster`` names a column, clustered by its units with the small-sample factor of Cameron and
Miller (2015); the p value is two-sided from a t distribution with the residual degrees of freedom
(independent rows) or the units - 1 (clustered). A test that cannot be fitted is skipped and
counted, never guessed."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats


@dataclass(frozen=True)
class Test:
    """One fitted association."""

    exposure: str
    outcome: str
    estimate: float
    se: float
    p_value: float
    n: int
    effect: float  # |estimate| in standard deviations of the outcome (and of a numeric exposure)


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


def _fit(x: np.ndarray, y: np.ndarray, units: np.ndarray | None) -> tuple[float, float, int] | None:
    """The coefficient of column 1 of ``x``, its standard error and degrees of freedom; None when
    ``x`` is not of full rank or the standard error is zero."""
    rows, columns = x.shape
    if np.linalg.matrix_rank(x) < columns or rows <= columns:
        return None
    q, r = np.linalg.qr(x)
    projected = q.T @ y
    beta = np.linalg.solve(r, projected)
    residual = y - q @ projected
    pivot = np.zeros(columns)
    pivot[1] = 1.0
    # X (X'X)^-1 e_1, so that the sandwich variance of the coefficient is a sum of squares
    direction = q @ np.linalg.solve(r.T, pivot)
    if units is None:
        leverage = np.minimum((q**2).sum(axis=1), 1 - 1e-9)
        se = float(np.sqrt(np.sum((direction * residual / (1 - leverage)) ** 2)))
        df = rows - columns
    else:
        count = int(units.max()) + 1
        if count < 2:
            return None
        totals = np.bincount(units, weights=direction * residual)
        scale = count / (count - 1) * (rows - 1) / (rows - columns)
        se = float(np.sqrt(scale * np.sum(totals**2)))
        df = count - 1
    if not math.isfinite(se) or se <= 0:
        return None
    return float(beta[1]), se, df


def association_scan(
    frame: pd.DataFrame,
    *,
    outcomes: list[str],
    exposures: list[str],
    adjust: dict[str, list[str]],
    cluster: str | None,
    min_rows: int,
    min_cell: int,
) -> tuple[list[Test], int]:
    """The fitted tests and the number of tests skipped. A pair is skipped when a column is
    missing or not numeric, the outcome or the exposure does not vary, fewer than ``min_rows``
    rows are complete, an exposure of two values has fewer than ``min_cell`` rows in an arm, or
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
            x_all = _numeric(frame[exposure]) if exposure in frame.columns else None
            if x_all is None:
                skipped += 1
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
