"""The table operations that look at how a regression fits: ``leverage``, ``residuals``,
``influence``, ``spread`` and ``form``.

``logos_tables.ops`` registers them. Each runs the registry program of a hypothesis through the
same ``prepare`` path as the registry, on the rows of the part the call names, and answers with
counts, quantiles and named conventions about the rows, never a row: no position, no value and no
single largest value of a row leaves. No threshold decides anything: a count above ``2p/n`` or
``4/n`` is a descriptive count with its convention named, and the agent reads it. An answer holds
no negative number: a signed value is a size and a sign.

``leverage`` reads the design alone and the outcome only through its empty cells, so it is
outcome-blind and may read the confirmation rows while the results are sealed. The other four read
the outcome with the design and answer only on the exploration rows: a call that names another
part gets the fixed reason ``exploration_rows_only``. The families are the linear and the logistic
regression; ``spread`` and ``form`` read the linear one only. Any other family, and a test the
family has no form of, gets the fixed reason ``unsupported``. A diagnostic is computed once and is
never a confirmatory result."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from logos_contract.artifacts import AnalysisFamily, DataCard, IndexedExperiment
from logos_contract.disclosure import DEFAULT_MIN_CELL
from logos_tables.blind_review import OUTCOME_JOINT
from logos_tables.relations import UNKNOWN_COLUMN, Rows, _part_rows
from pydantic import BaseModel
from scipy import stats
from statsmodels.discrete.discrete_model import Logit
from statsmodels.genmod.families import Binomial
from statsmodels.genmod.generalized_linear_model import GLM
from statsmodels.regression.linear_model import OLS
from statsmodels.stats.diagnostic import het_breuschpagan, linear_reset
from statsmodels.stats.outliers_influence import GLMInfluence, OLSInfluence

from logos_analysis.program import prepare
from logos_analysis.registry.core import CI_LEVEL, Analysis, NotComputedError
from logos_analysis.registry.regression import _column, _design, _is_numeric, _logit, _ols

EXPLORATION_ONLY = "exploration_rows_only"
EXPLORATION_PART = "exploration"
UNSUPPORTED = "unsupported"
TOO_FEW_ROWS = "too_few_rows"
#: The families a diagnostic can read.
LINEAR = AnalysisFamily.linear_regression
LOGISTIC = AnalysisFamily.logistic_regression
#: The studentized residuals the count of ``residuals`` goes beyond.
BEYOND = 3.0
_TERCILES = ("low", "middle", "high")
_QUANTILES = {"p5": 0.05, "p25": 0.25, "median": 0.5, "p75": 0.75, "p95": 0.95}
_COOK_QUANTILES = {"median": 0.5, "p75": 0.75, "p90": 0.9, "p95": 0.95}


class DiagnoseArgs(BaseModel):
    program: dict[str, Any]
    card: dict[str, Any]
    rows: Rows | None = None
    seed: int = 0
    outcomes: list[str] = []
    min_cell: int = DEFAULT_MIN_CELL


def _signed(x: float) -> dict[str, Any]:
    return {"abs": abs(float(x)), "negative": bool(x < 0)}


def _quantiles(values: np.ndarray, at: dict[str, float], signed: bool) -> dict[str, Any]:
    found = np.quantile(values, list(at.values()))
    return {k: (_signed(v) if signed else float(v)) for k, v in zip(at, found, strict=True)}


class _Fit:
    """A fitted regression of the program on its rows: the design, the fit and what the influence
    of each row says. A linear fit gives studentized residuals and Cook's distances of the least
    squares fit; a logistic fit gives studentized deviance residuals and the Cook's distances of
    the binomial fit. Nothing of it leaves but through the functions below."""

    def __init__(self, analysis: Analysis) -> None:
        self.analysis = analysis
        self.logistic = analysis.row.family == LOGISTIC
        if self.logistic:
            self.design, self.result = _logit(analysis)
            self.exog = np.column_stack([np.ones(len(self.design.x)), self.design.x.to_numpy()])
            self.outcome = np.asarray(self.result.model.endog)
            glm = GLM(self.outcome, self.exog, family=Binomial()).fit()
            self.influence = GLMInfluence(glm)
            hat = np.asarray(self.influence.hat_matrix_diag)
            self.student = np.asarray(glm.resid_deviance) / np.sqrt(1 - hat)
        else:
            self.design, self.exog, self.result = _ols(analysis)
            self.outcome = self.result.model.endog
            self.influence = OLSInfluence(self.result)
            self.student = np.asarray(self.influence.resid_studentized_external)
        self.n, self.p = self.exog.shape

    @property
    def cooks(self) -> np.ndarray:
        return np.asarray(self.influence.cooks_distance[0])

    @property
    def fitted(self) -> np.ndarray:
        return np.asarray(self.result.fittedvalues)

    @property
    def resid(self) -> np.ndarray:
        return np.asarray(self.result.resid)

    def exposure(self, keep: np.ndarray) -> tuple[float, bool]:
        """The exposure coefficient on the rows ``keep`` selects (a log odds ratio for a logistic
        fit), and whether its interval excludes zero: HC3 with a t reference for a linear fit,
        the Wald interval for a logistic one."""
        if self.logistic:
            fit = Logit(self.outcome[keep], self.exog[keep], check_rank=False).fit(
                method="newton", maxiter=200, disp=0
            )
        else:
            fit = OLS(self.outcome[keep], self.exog[keep]).fit(cov_type="HC3", use_t=True)
        low, high = np.asarray(fit.conf_int(alpha=1 - CI_LEVEL))[1]
        return float(fit.params[1]), bool(low > 0 or high < 0)

    def linear(self) -> None:
        """Only a linear fit has a fitted value, a raw residual and a functional form to test."""
        if self.logistic:
            raise NotComputedError(UNSUPPORTED)


def _scope(frame: pd.DataFrame, a: DiagnoseArgs, program: IndexedExperiment) -> Any:
    """The rows of the call's part, or the error answer when a named column is missing."""
    named = {*program.outcome, *program.exposure, *program.covariates}
    named |= {v for t in program.transforms for v in t.variables}
    if a.rows is not None and a.rows.unit_column is not None:
        named.add(a.rows.unit_column)
    produced = {t.into for t in program.transforms if t.into}
    if not (named - produced) <= {str(c) for c in frame.columns}:
        return {"error": UNKNOWN_COLUMN}
    return _part_rows(frame, a.rows)


def _analysis(
    key: str, frame: pd.DataFrame, args: dict[str, Any], blind: bool
) -> tuple[Analysis, DiagnoseArgs, int] | dict[str, Any]:
    """The analysis the call asks about, or the answer that says why there is none."""
    a = DiagnoseArgs.model_validate(args)
    if not blind and (a.rows is None or a.rows.parts != [EXPLORATION_PART]):
        return {key: {"reason": EXPLORATION_ONLY}}
    program = IndexedExperiment.model_validate(a.program)
    if blind and {*program.exposure, *program.covariates} & set(a.outcomes):
        return {"error": OUTCOME_JOINT}
    scoped = _scope(frame, a, program)
    if isinstance(scoped, dict):
        return scoped
    n_rows = len(scoped)
    if n_rows == 0:
        return {key: {"reason": TOO_FEW_ROWS, "n_rows": 0}}
    if program.family not in (LINEAR, LOGISTIC):
        return {key: {"reason": UNSUPPORTED, "n_rows": n_rows}}
    unit = None if a.rows is None else a.rows.unit_column
    analysis = prepare(program, DataCard.model_validate(a.card), scoped, a.seed, unit_column=unit)
    if isinstance(analysis, str):
        return {key: {"reason": analysis, "n_rows": n_rows}}
    return analysis, a, n_rows


def _answer(key: str, analysis: Analysis, a: DiagnoseArgs, n_rows: int, body: Any) -> Any:
    try:
        return {key: {**body(analysis, a), "n_rows": n_rows}}
    except NotComputedError as error:
        return {key: {"reason": error.reason, "n_rows": n_rows}}


def _run(key: str, frame: pd.DataFrame, args: dict[str, Any], blind: bool, body: Any) -> Any:
    found = _analysis(key, frame, args, blind)
    if isinstance(found, dict):
        return found
    analysis, a, n_rows = found
    return _answer(key, analysis, a, n_rows, body)


# -- leverage ----------------------------------------------------------------------------------


def _leverage(analysis: Analysis, a: DiagnoseArgs) -> dict[str, Any]:
    """The hat values of the design. The outcome is not read: its present cells only select the
    rows that the analysis keeps."""
    x = np.column_stack([np.ones(len(analysis.frame)), _design(analysis).x.to_numpy()])
    hat = np.sum(x * np.linalg.pinv(x).T, axis=1)
    n, p = x.shape
    above = int((hat > 2 * p / n).sum())
    return {
        "n": n,
        "p": p,
        "quantiles": _quantiles(hat, {**_QUANTILES, "p99": 0.99}, False),
        "n_above": above,
        "share": above / n,
        "convention": "2p/n",
    }


def leverage(frame: pd.DataFrame, args: dict[str, Any]) -> dict[str, Any]:
    return _run("leverage", frame, args, True, _leverage)


# -- residuals ---------------------------------------------------------------------------------


def _residuals(analysis: Analysis, a: DiagnoseArgs) -> dict[str, Any]:
    fit = _Fit(analysis)
    r = fit.student
    out: dict[str, Any] = {
        "n": fit.n,
        "p": fit.p,
        "quantiles": _quantiles(r, _QUANTILES, True),
        "n_beyond": int((np.abs(r) > BEYOND).sum()),
        "beyond": BEYOND,
        "skew": _signed(stats.skew(r)),
        "kurtosis": _signed(stats.kurtosis(r)),
    }
    if not fit.logistic:  # the deviance residuals of a binary outcome are not meant to be normal
        out["normality"] = {"method": "jarque_bera", "p_value": float(stats.jarque_bera(r).pvalue)}
    return out


def residuals(frame: pd.DataFrame, args: dict[str, Any]) -> dict[str, Any]:
    return _run("residuals", frame, args, False, _residuals)


# -- influence ---------------------------------------------------------------------------------


def _influence(analysis: Analysis, a: DiagnoseArgs) -> dict[str, Any]:
    fit = _Fit(analysis)
    cooks = fit.cooks
    drop = min(a.min_cell, fit.n - fit.p - 1)
    if drop < 1:
        raise NotComputedError(TOO_FEW_ROWS)
    keep = np.ones(fit.n, dtype=bool)
    keep[np.argsort(cooks)[-drop:]] = False
    value, excludes = fit.exposure(np.ones(fit.n, dtype=bool))
    after, excludes_after = fit.exposure(keep)
    above = int((cooks > 4 / fit.n).sum())
    return {
        "n": fit.n,
        "p": fit.p,
        "quantiles": _quantiles(cooks, _COOK_QUANTILES, False),
        "n_above": above,
        "convention": "4/n",
        "n_dropped": drop,
        "estimate": _signed(value),
        "estimate_after": _signed(after),
        "same_sign": bool((value < 0) == (after < 0)),
        "excludes_zero": excludes,
        "excludes_zero_after": excludes_after,
    }


def influence(frame: pd.DataFrame, args: dict[str, Any]) -> dict[str, Any]:
    return _run("influence", frame, args, False, _influence)


# -- spread ------------------------------------------------------------------------------------


def _groups(values: np.ndarray, min_cell: int) -> dict[str, np.ndarray]:
    """The rows in each third of ``values`` that holds at least ``min_cell`` rows."""
    cuts = np.quantile(values, [1 / 3, 2 / 3])
    code = np.searchsorted(cuts, values, side="right")
    return {w: code == i for i, w in enumerate(_TERCILES) if (code == i).sum() >= min_cell}


def _spread(analysis: Analysis, a: DiagnoseArgs) -> dict[str, Any]:
    fit = _Fit(analysis)
    fit.linear()
    r = fit.resid
    by_fitted = {w: float(np.std(r[m], ddof=1)) for w, m in _groups(fit.fitted, a.min_cell).items()}
    by_level: dict[str, dict[str, float]] = {}
    for name in analysis.row.covariates:
        cells = _column(analysis, name)
        if _is_numeric(cells):
            continue
        levels = {
            str(level): float(np.std(r[(cells == level).to_numpy()], ddof=1))
            for level in sorted(cells.unique())
            if (cells == level).sum() >= max(a.min_cell, 2)
        }
        if levels:
            by_level[name] = levels
    out: dict[str, Any] = {
        "n": fit.n,
        "p": fit.p,
        "heteroscedasticity": {
            "method": "breusch_pagan",
            "p_value": float(het_breuschpagan(fit.result.resid, fit.exog)[1]),
        },
        "by_fitted": by_fitted,
        "by_level": by_level,
    }
    if {"low", "high"} <= set(by_fitted) and by_fitted["low"] > 0:
        out["ratio"] = by_fitted["high"] / by_fitted["low"]
    return out


def spread(frame: pd.DataFrame, args: dict[str, Any]) -> dict[str, Any]:
    return _run("spread", frame, args, False, _spread)


# -- form --------------------------------------------------------------------------------------


def _form(analysis: Analysis, a: DiagnoseArgs) -> dict[str, Any]:
    fit = _Fit(analysis)
    fit.linear()
    reset = linear_reset(fit.result, power=3, test_type="fitted", use_f=True)
    out: dict[str, Any] = {
        "n": fit.n,
        "p": fit.p,
        "reset": {"method": "ramsey_reset", "p_value": float(reset.pvalue)},
    }
    exposure = _column(analysis, analysis.row.exposure[0])
    if _is_numeric(exposure) and exposure.nunique() > 3:
        values = exposure.to_numpy(dtype=float)
        out["by_exposure"] = {
            w: _signed(float(fit.resid[m].mean())) for w, m in _groups(values, a.min_cell).items()
        }
    return out


def form(frame: pd.DataFrame, args: dict[str, Any]) -> dict[str, Any]:
    return _run("form", frame, args, False, _form)


# -- on an analysis already prepared -------------------------------------------------------------

KINDS = ("leverage", "residuals", "influence", "spread", "form")


def on_analysis(kind: str, analysis: Analysis, min_cell: int = DEFAULT_MIN_CELL) -> dict[str, Any]:
    """The answer of ``kind`` for an analysis the caller prepared on rows it may read, in the form
    of the table operation. The caller owns which rows those are: the operations above answer on
    the exploration part only because the table gives them the split. The answer holds no row,
    but the caller still passes it through the firewall's key check (``screen_answer``)."""
    bodies = {
        "leverage": _leverage,
        "residuals": _residuals,
        "influence": _influence,
        "spread": _spread,
        "form": _form,
    }
    if kind not in bodies:
        raise ValueError(f"unknown diagnostic {kind!r}; the kinds are {', '.join(KINDS)}")
    if analysis.row.family not in (LINEAR, LOGISTIC):
        return {kind: {"reason": UNSUPPORTED, "n_rows": len(analysis.frame)}}
    args = DiagnoseArgs(program={}, card={}, min_cell=min_cell)
    return _answer(kind, analysis, args, len(analysis.frame), bodies[kind])
