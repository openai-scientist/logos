"""Multiple imputation of a table under missing at random, delta adjustment of the imputed
outcome for departures from it, and the pooled linear coefficient of one exposure.

The imputation follows the chained equations of van Buuren and Groothuis-Oudshoorn (R ``mice``):
each incomplete numeric column is imputed in turn from all other columns by predictive mean
matching (five donors, the Bayesian draw of the coefficients, matching type 1). The delta
adjustment of the controlled-imputation literature (Cro et al. 2020; the TARMOS guidance of
Lee et al. 2021) shifts the imputed outcome values, and only those, by a multiple of the
standard deviation of the observed outcome, after the imputation under missing at random; the
covariates keep their imputation under missing at random. One shift for every row moves the
exposure coefficient only through how the share of missing outcomes differs with the exposure (in
the ADAPT example of Cro et al., section 4.1, the effect grew "since more patients in the placebo
arm deviated"), so it cannot tip a contrast where both arms miss alike. Cro et al. (section 4.2)
let the shift differ by treatment group; the shift that follows the exposure does that, shifting
only the arm that is not the reference, and, for an exposure that is a number, shifting in
proportion to the exposure (an offset on the slope, which Cro et al. name as possible and do not
develop). Each completed table is fitted by least
squares with the HC3 covariance, and the estimates are pooled with Rubin's rules and the
Barnard-Rubin degrees of freedom (``mice::pool.scalar``).

``tipping_point`` is the smallest shift in the grid at which the pooled estimate falls on the
other side of the smallest effect of interest than the estimate under missing at random.
The functions return numbers only; no row and no cell value leaves this module."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

CYCLES = 10  # chained-equation sweeps over the incomplete columns
DONORS = 5  # observed values that predictive mean matching draws from
_RIDGE = 1e-5  # relative ridge of the imputation regression, as in mice
_LAMBDA_FLOOR = 1e-4  # smallest fraction of missing information, as in mice

TOO_FEW_ROWS = "too_few_rows"
CATEGORICAL_MISSING = "categorical_missing"
NO_EXPOSURE_VARIATION = "no_exposure_variation"
UNKNOWN_VARIABLE = "unknown_variable"


class ImputationError(Exception):
    """The table cannot be imputed or fitted; ``reason`` is one of the fixed codes above."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


@dataclass(frozen=True)
class Pooled:
    """One pooled estimate: the Rubin-pooled value, its total variance, the Barnard-Rubin
    degrees of freedom and the fraction of missing information."""

    value: float
    variance: float
    df: float
    fmi: float

    def interval(self, level: float = 0.95) -> tuple[float, float]:
        half = float(stats.t.ppf(1 - (1 - level) / 2, self.df)) * math.sqrt(self.variance)
        return self.value - half, self.value + half

    @property
    def p_value(self) -> float:
        z = abs(self.value) / math.sqrt(self.variance)
        return float(2 * stats.t.sf(z, self.df))


def design_matrix(
    frame: pd.DataFrame,
    outcome: str,
    exposure: str,
    covariates: list[str],
    reference_level: str | None,
) -> tuple[np.ndarray, list[str]]:
    """The numeric table of the analysis: the outcome, the exposure (a number, or 1 where a
    two-level exposure is not the reference level), then the covariates (a categorical covariate
    as dummy columns). A cell that is missing stays NaN. ``ImputationError`` when a name is not a
    column, the outcome is not a number, or a categorical column has a missing cell."""
    names = [outcome, exposure, *covariates]
    if any(n not in frame.columns for n in names):
        raise ImputationError(UNKNOWN_VARIABLE)
    y = frame[outcome]
    if not pd.api.types.is_numeric_dtype(y) or pd.api.types.is_bool_dtype(y):
        raise ImputationError(CATEGORICAL_MISSING)
    columns: dict[str, pd.Series] = {outcome: y.astype(float)}
    for name in [exposure, *covariates]:
        series = frame[name]
        if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
            columns[name] = series.astype(float)
            continue
        if series.isna().any():
            raise ImputationError(CATEGORICAL_MISSING)
        levels = sorted(series.astype(str).unique())
        text = series.astype(str)
        if name == exposure:
            if len(levels) != 2 or reference_level not in levels:
                raise ImputationError(NO_EXPOSURE_VARIATION)
            columns[name] = (text != reference_level).astype(float)
        else:
            for level in levels[1:]:
                columns[f"{name}={level}"] = (text == level).astype(float)
    return np.column_stack([c.to_numpy() for c in columns.values()]), list(columns)


def _draw_coefficients(
    x: np.ndarray, y: np.ndarray, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """The least squares coefficients and one posterior draw of them (the ``norm`` draw of
    mice: a scaled inverse chi-square variance, then a normal draw of the coefficients)."""
    xtx = x.T @ x
    ridge = _RIDGE * np.diag(np.diag(xtx))
    inverse = np.linalg.inv(xtx + ridge)
    beta = inverse @ (x.T @ y)
    resid = y - x @ beta
    df = len(y) - x.shape[1]
    if df < 1:
        raise ImputationError(TOO_FEW_ROWS)
    sigma = math.sqrt(float(resid @ resid) / float(rng.chisquare(df)))
    chol = np.linalg.cholesky((inverse + inverse.T) / 2)
    return beta, beta + sigma * (chol @ rng.standard_normal(x.shape[1]))


def _match(
    observed: np.ndarray, target: np.ndarray, values: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    """For each predicted value in ``target`` one of the ``DONORS`` observed values whose
    prediction is nearest, chosen at random."""
    donors = min(DONORS, len(observed))
    drawn = np.empty(len(target))
    for start in range(0, len(target), 500):
        part = target[start : start + 500]
        distance = np.abs(part[:, None] - observed[None, :])
        nearest = np.argpartition(distance, donors - 1, axis=1)[:, :donors]
        pick = rng.integers(0, donors, size=len(part))
        drawn[start : start + 500] = values[nearest[np.arange(len(part)), pick]]
    return drawn


def impute(data: np.ndarray, rng: np.random.Generator, cycles: int = CYCLES) -> np.ndarray:
    """One completed copy of ``data`` (NaN marks a missing cell) by chained equations with
    predictive mean matching. Columns that are complete stay as they are."""
    missing = np.isnan(data)
    filled = data.copy()
    incomplete = [j for j in range(data.shape[1]) if missing[:, j].any()]
    for j in incomplete:
        observed = data[~missing[:, j], j]
        if len(observed) < 2:
            raise ImputationError(TOO_FEW_ROWS)
        filled[missing[:, j], j] = rng.choice(observed, size=int(missing[:, j].sum()))
    for _ in range(cycles):
        for j in incomplete:
            others = [c for c in range(data.shape[1]) if c != j]
            x = np.column_stack([np.ones(len(data)), filled[:, others]])
            seen = ~missing[:, j]
            beta, drawn = _draw_coefficients(x[seen], data[seen, j], rng)
            filled[~seen, j] = _match(x[seen] @ beta, x[~seen] @ drawn, data[seen, j], rng)
    return filled


def fit(filled: np.ndarray) -> tuple[float, float, int]:
    """The coefficient of the exposure (column 1) in the least squares fit of the outcome
    (column 0) on a constant and the other columns, its HC3 variance and the residual degrees of
    freedom. ``ImputationError`` when the exposure is not identified."""
    y = filled[:, 0]
    x = np.column_stack([np.ones(len(filled)), filled[:, 1:]])
    if np.ptp(x[:, 1]) == 0:
        raise ImputationError(NO_EXPOSURE_VARIATION)
    bread = np.linalg.pinv(x.T @ x)
    beta = bread @ (x.T @ y)
    leverage = np.einsum("ij,jk,ik->i", x, bread, x)
    scaled = x * ((y - x @ beta) / (1 - leverage))[:, None]
    meat = scaled.T @ scaled
    rank = int(np.linalg.matrix_rank(x))
    return float(beta[1]), float((bread @ meat @ bread)[1, 1]), len(y) - rank


def exposure_weights(filled: np.ndarray) -> np.ndarray:
    """How much of a shift each row's imputed outcome takes when the shift follows the exposure
    (column 1): 1 in the arm that is not the reference and 0 in the reference arm for an exposure
    of two values coded 0 and 1; the exposure in standard deviations from its mean for a number,
    so a slope moves by the shift per standard deviation of the exposure."""
    x = filled[:, 1]
    if set(np.unique(x)) <= {0.0, 1.0}:
        return x.copy()
    spread = float(x.std(ddof=1)) if len(x) > 1 else 0.0
    return (x - x.mean()) / spread if spread > 0 else np.zeros_like(x)


def shift_outcome(
    filled: np.ndarray, outcome_missing: np.ndarray, shift: float, by_exposure: bool = False
) -> np.ndarray:
    """``filled`` with ``shift`` added to the imputed values of the outcome (column 0). With
    ``by_exposure`` each imputed value takes the shift times its row's ``exposure_weights``:
    a shift common to every row moves a difference between arms only through the difference of
    their shares of missing outcomes, so it cannot tip a contrast."""
    shifted = filled.copy()
    if by_exposure:
        shifted[outcome_missing, 0] += shift * exposure_weights(filled)[outcome_missing]
    else:
        shifted[outcome_missing, 0] += shift
    return shifted


def rubin(estimates: list[float], variances: list[float], df_complete: float) -> Pooled:
    """Rubin's rules for one scalar over ``m`` completed tables, with the Barnard-Rubin degrees
    of freedom of ``mice::pool.scalar`` (``df_complete`` is the residual degrees of freedom of
    the fit on a complete table)."""
    m = len(estimates)
    q = np.asarray(estimates)
    within = float(np.mean(variances))
    between = float(np.var(q, ddof=1))
    total = within + (1 + 1 / m) * between
    lam = max((1 + 1 / m) * between / total, _LAMBDA_FLOOR)
    old = (m - 1) / lam**2
    observed = (df_complete + 1) / (df_complete + 3) * df_complete * (1 - lam)
    df = old * observed / (old + observed)
    ratio = (1 + 1 / m) * between / within
    return Pooled(float(q.mean()), total, df, (ratio + 2 / (df + 3)) / (ratio + 1))


def pool_shifted(
    filled: list[np.ndarray], outcome_missing: np.ndarray, shift: float, by_exposure: bool = False
) -> Pooled:
    """The pooled exposure coefficient over the completed tables with the imputed outcome shifted
    by ``shift`` (``shift_outcome``)."""
    fits = [fit(shift_outcome(f, outcome_missing, shift, by_exposure)) for f in filled]
    return rubin([f[0] for f in fits], [f[1] for f in fits], fits[0][2])


def tipping_point(
    grid: dict[float, Pooled], sesoi: float | None
) -> tuple[float | None, bool | None]:
    """(the smallest shift whose estimate is on the other side of ``sesoi`` than the estimate at
    shift 0, and whether the estimate at shift 0 reaches ``sesoi``). The side is the size of the
    estimate against ``sesoi``. Shifts of the same size are taken lowest first. No point (None)
    when no shift in the grid crosses, and (None, None) without a ``sesoi``."""
    if sesoi is None:
        return None, None
    reaches = abs(grid[0.0].value) >= sesoi
    for shift in sorted(grid, key=lambda s: (abs(s), s)):
        if (abs(grid[shift].value) >= sesoi) != reaches:
            return shift, reaches
    return None, reaches


def sensitivity(
    frame: pd.DataFrame,
    *,
    outcome: str,
    exposure: str,
    covariates: list[str],
    reference_level: str | None,
    seed: int,
    imputations: int,
    deltas: list[float],
    sesoi: float | None,
    min_rows: int,
    by_exposure: bool = False,
) -> dict:
    """The pooled exposure coefficient under missing at random and under each shift of the
    imputed outcome, in standard deviations of the observed outcome, plus the tipping point.
    ``by_exposure`` makes the shift follow the exposure (``shift_outcome``).

    Returns ``{"outcome_sd", "rows", "complete_case", "grid", "tipping", "reaches"}`` where
    ``grid`` maps each shift (0 first) to its ``Pooled``. ``ImputationError`` carries the reason
    the table cannot be served."""
    data, _ = design_matrix(frame, outcome, exposure, covariates, reference_level)
    if len(data) < min_rows:
        raise ImputationError(TOO_FEW_ROWS)
    outcome_missing = np.isnan(data[:, 0])
    seen = data[~outcome_missing, 0]
    if len(seen) < 2:
        raise ImputationError(TOO_FEW_ROWS)
    sd = float(seen.std(ddof=1))
    complete = data[~np.isnan(data).any(axis=1)]
    if len(complete) < min_rows:
        raise ImputationError(TOO_FEW_ROWS)
    rng = np.random.default_rng(seed)
    filled = [impute(data, rng) for _ in range(imputations)]
    grid = {
        shift: pool_shifted(filled, outcome_missing, shift * sd, by_exposure)
        for shift in dict.fromkeys([0.0, *deltas])
    }
    point, reaches = tipping_point(grid, sesoi)
    value, variance, df = fit(complete)
    return {
        "outcome_sd": sd,
        "rows": len(data),
        "complete_case": Pooled(value, variance, float(df), 0.0),
        "grid": grid,
        "tipping": point,
        "reaches": reaches,
    }
