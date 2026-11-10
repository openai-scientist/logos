"""The average marginal effect of the exposure of a logistic regression: the average over the
analysed rows of the change in the predicted probability of the event, with a delta-method
interval.

A numeric exposure gives the average derivative of the probability in the exposure (per one unit,
the scale of the model's coefficient). An exposure with two values, a level other than the
reference or a numeric 0/1, gives the average difference of the probability between the exposed and
the reference value, with every other column left at its own value in each row. The interval uses
the covariance of the fitted model, so a model clustered by unit gives a clustered interval."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from logos_contract.artifacts import AnalysisFamily
from scipy import special, stats

from logos_analysis.registry.core import CI_LEVEL, Analysis, NotComputedError
from logos_analysis.registry.regression import _is_numeric, _logit

DERIVATIVE, DIFFERENCE = "derivative", "difference"


@dataclass(frozen=True)
class MarginalEffect:
    """``kind`` says how the change was read: ``derivative`` or ``difference``."""

    kind: str
    value: float
    se: float
    ci_low: float
    ci_high: float
    p_value: float
    n_used: int


def _binary_exposure(analysis: Analysis, column: np.ndarray) -> bool:
    exposure = analysis.frame[analysis.row.exposure[0]]
    return not _is_numeric(exposure) or set(np.unique(column)) <= {0.0, 1.0}


def average_marginal_effect(analysis: Analysis) -> MarginalEffect:
    """The average marginal effect of the exposure of the row's logistic regression.
    ``NotComputedError`` when the model does not fit or the analysis has a survey design (the
    average would need the design weights)."""
    if analysis.row.family != AnalysisFamily.logistic_regression or analysis.design is not None:
        raise NotComputedError("unsupported")
    design, result = _logit(analysis)
    exog = np.column_stack([np.ones(len(design.x)), design.x.to_numpy()])
    beta = np.asarray(result.params, dtype=float)
    cov = np.asarray(result.cov_params(), dtype=float)
    column = exog[:, 1]
    if _binary_exposure(analysis, column):
        kind = DIFFERENCE
        high, low = exog.copy(), exog.copy()
        high[:, 1], low[:, 1] = 1.0, 0.0
        p_high, p_low = special.expit(high @ beta), special.expit(low @ beta)
        value = float(np.mean(p_high - p_low))
        gradient = (
            (p_high * (1 - p_high))[:, None] * high - (p_low * (1 - p_low))[:, None] * low
        ).mean(axis=0)
    else:
        kind = DERIVATIVE
        p = special.expit(exog @ beta)
        slope = p * (1 - p)
        value = float(beta[1] * np.mean(slope))
        gradient = (beta[1] * (slope * (1 - 2 * p))[:, None] * exog).mean(axis=0)
        gradient[1] += float(np.mean(slope))
    se = float(np.sqrt(gradient @ cov @ gradient))
    if not np.isfinite([value, se]).all() or se <= 0:
        raise NotComputedError("error")
    quantile = float(stats.norm.ppf(1 - (1 - CI_LEVEL) / 2))
    return MarginalEffect(
        kind=kind,
        value=value,
        se=se,
        ci_low=value - quantile * se,
        ci_high=value + quantile * se,
        p_value=float(2 * stats.norm.sf(abs(value / se))),
        n_used=int(len(exog)),
    )
