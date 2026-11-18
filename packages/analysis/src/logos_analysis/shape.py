"""The shape of the relation between a numeric exposure and a numeric outcome under the planned
linear model: the adjusted mean outcome in each fifth of the exposure, and one check of the
straight line.

A diagnostic of the planned model, outside the plan. The fifths are cut on the rows the model
used. The adjusted mean of a fifth is the model's mean outcome with every row placed in that fifth
and its covariates left as they are (the model with the exposure as fifths, standardised over
the rows), with an interval from the model's own covariance of the coefficients (HC3, or CR1 by a
repeated unit, with a t reference as the registry's linear family does). The straight-line check
is the t test of the squared exposure added to the planned model. A fifth under ``MIN_ROWS`` rows
is not shown, and with fewer rows than that in some fifth the shape is a gap.

The numbers have no verdict: when the line is a poor description, that is a flag and a limit of
the planned estimate, which this module does not change."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from logos_contract.artifacts import AnalysisFamily
from scipy import stats
from statsmodels.regression.linear_model import OLS

from logos_analysis.registry import CI_LEVEL, Analysis, NotComputedError
from logos_analysis.registry.regression import _CR1, _design, _fit_quietly, cluster_groups

#: Fewest rows a fifth must hold for its mean to be shown.
MIN_ROWS = 5
FIFTHS = 5
#: What the check is, in the words a reader of the number needs.
LINE_CHECK = (
    "the planned model with the squared exposure added: the t test of the squared term, with the "
    "standard errors of the planned model"
)
DIAGNOSTIC = (
    "a diagnostic of the planned model, outside the plan: it changes no verdict; when it shows "
    "the straight line to be a poor description, that is a limit of the planned estimate"
)


def _gap(reason: str) -> dict[str, Any]:
    return {"status": "gap", "gap": reason}


def _fit(y: np.ndarray, exog: np.ndarray, groups: np.ndarray | None):
    model = OLS(y, exog)
    if groups is None:
        return _fit_quietly(lambda: model.fit(cov_type="HC3", use_t=True))
    return _fit_quietly(
        lambda: model.fit(cov_type="cluster", cov_kwds={"groups": groups, **_CR1}, use_t=True)
    )


def _quantile(df: float) -> float:
    return float(stats.t.ppf(1 - (1 - CI_LEVEL) / 2, df))


def exposure_shape(analysis: Analysis, parts: int = FIFTHS) -> dict[str, Any]:
    """``{"status": "computed", ...}`` with the cut points, the adjusted mean outcome and its
    interval in each part of the exposure, and the straight-line check; ``{"status": "gap",
    "gap": reason}`` when the planned model is not a linear regression of one numeric exposure on
    a numeric outcome with independent rows or rows of a repeated unit, or the exposure cannot be
    cut in at least three parts of ``MIN_ROWS`` rows."""
    row = analysis.row
    if row.family != AnalysisFamily.linear_regression:
        return _gap("the shape is checked for a linear regression of a numeric outcome")
    if analysis.design is not None:
        return _gap("the shape is not checked under a survey design")
    if len(row.exposure) != 1 or len(row.outcome) != 1:
        return _gap("the shape needs one exposure and one outcome")
    exposure = analysis.frame[row.exposure[0]]
    outcome = analysis.frame[row.outcome[0]]
    if exposure.dtype.kind not in "fiu" or outcome.dtype.kind not in "fiu":
        return _gap("the shape needs a numeric exposure and a numeric outcome")
    try:
        design = _design(analysis)
        groups = cluster_groups(analysis)
    except NotComputedError as error:
        return _gap(f"the planned model does not fit ({error.reason})")
    x = exposure.astype(float).to_numpy()
    codes, edges = pd.qcut(x, parts, labels=False, duplicates="drop", retbins=True)
    count = int(np.max(codes)) + 1
    sizes = np.bincount(codes.astype(int), minlength=count)
    if count < 3 or sizes.min() < MIN_ROWS:
        return _gap(
            f"the exposure does not cut into at least three parts of {MIN_ROWS} rows or more"
        )
    covariates = design.x.drop(columns=design.exposure_columns).to_numpy(dtype=float)
    y = outcome.astype(float).to_numpy()
    rows = len(y)
    levels = np.zeros((rows, count - 1))
    for k in range(1, count):
        levels[:, k - 1] = codes == k
    try:
        fitted = _fit(y, np.column_stack([np.ones(rows), levels, covariates]), groups)
        centred = x - x.mean()
        squared = _fit(y, np.column_stack([np.ones(rows), x, centred**2, covariates]), groups)
    except NotComputedError as error:
        return _gap(f"the model does not fit ({error.reason})")
    df = float(fitted.df_resid) if groups is None else float(len(np.unique(groups)) - 1)
    quantile = _quantile(df)
    covariance = np.asarray(fitted.cov_params())
    cover = covariates.mean(axis=0) if covariates.shape[1] else np.zeros(0)
    shown: list[dict[str, Any]] = []
    for k in range(count):
        point = np.concatenate(
            [[1.0], np.eye(count - 1)[k - 1] if k else np.zeros(count - 1), cover]
        )
        mean = float(point @ np.asarray(fitted.params))
        se = float(np.sqrt(point @ covariance @ point))
        shown.append(
            {
                "part": k + 1,
                "n": int(sizes[k]),
                "above": None if k == 0 else float(edges[k]),
                "up_to": None if k == count - 1 else float(edges[k + 1]),
                "exposure_mean": float(x[codes == k].mean()),
                "mean": mean,
                "ci_low": mean - quantile * se,
                "ci_high": mean + quantile * se,
            }
        )
    at = 2  # the squared term follows the intercept and the exposure
    df_line = float(squared.df_resid) if groups is None else float(len(np.unique(groups)) - 1)
    coefficient, se_line = float(squared.params[at]), float(squared.bse[at])
    reach = _quantile(df_line) * se_line
    p_value = float(squared.pvalues[at])
    return {
        "status": "computed",
        "exposure": row.exposure[0],
        "outcome": row.outcome[0],
        "adjusted_for": list(row.covariates),
        "se_method": "hc3" if groups is None else "cluster_cr1",
        "n_used": rows,
        "parts": shown,
        "straight_line": {
            "check": LINE_CHECK,
            "squared_coefficient": coefficient,
            "ci_low": coefficient - reach,
            "ci_high": coefficient + reach,
            "p_value": p_value,
            "alpha": row.alpha,
            "departs": p_value < row.alpha,
        },
        "label": DIAGNOSTIC,
    }
