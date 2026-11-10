"""The one analysis every arm runs: the registry's linear regression of the outcome on the exposure
and the covariates, complete cases, HC3 errors, or errors clustered by unit when a cluster is named.

Only the design differs between arms (the rows, the covariates, the cluster, the codes read as
missing); the statistics are those of ``logos_analysis``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from logos_analysis.frame import repeated_unit_codes
from logos_analysis.registry import estimate
from logos_analysis.registry.core import Analysis, NotComputedError
from logos_contract.artifacts import AnalysisFamily, IndexedExperiment

REFERENCE_LEVEL = "No"


@dataclass(frozen=True)
class Fit:
    value: float
    ci_low: float
    ci_high: float
    p_value: float
    n_used: int
    n_exposed: int


def fit(
    frame: pd.DataFrame,
    *,
    exposure: str,
    outcome: str,
    covariates: tuple[str, ...],
    rows: np.ndarray,
    cluster_by: str | None = None,
    coded_missing: tuple[float, ...] = (),
) -> Fit | None:
    """The estimate of the exposure on the rows chosen, or None when the registry cannot give
    one (a covariate that does not vary, an exposure with one level, too few rows)."""
    data = frame.loc[rows, [outcome, exposure, *covariates]].copy()
    data[outcome] = pd.to_numeric(data[outcome], errors="coerce")
    for code in coded_missing:
        data.loc[data[outcome] == code, outcome] = np.nan
    units = frame.loc[rows, cluster_by] if cluster_by else None
    keep = data.notna().all(axis=1)
    data = data[keep]
    if len(data) < 10:
        return None
    for name in covariates:
        if pd.api.types.is_numeric_dtype(data[name]):
            data[name] = data[name].astype(float)
        else:
            data[name] = data[name].astype(str)
    data[exposure] = data[exposure].astype(str)
    row = IndexedExperiment(
        experiment_id="U1",
        type="analysis",
        hypothesis_ids=["H1"],
        datasets=["D1"],
        baselines=[],
        metrics=[],
        controls=[],
        plan_section="## U1",
        family=AnalysisFamily.linear_regression,
        exposure=[exposure],
        outcome=[outcome],
        covariates=list(covariates),
        reference_level=REFERENCE_LEVEL,
    )
    codes = repeated_unit_codes(units[keep].reset_index(drop=True)) if units is not None else None
    analysis = Analysis(
        row=row,
        frame=data.reset_index(drop=True),
        levels={},
        seed=1,
        units=codes,
        unit_column=cluster_by,
    )
    try:
        result = estimate(analysis)
    except NotComputedError:
        return None
    exposed = int((data[exposure] != REFERENCE_LEVEL).sum())
    return Fit(result.value, result.ci_low, result.ci_high, result.p_value, result.n_used, exposed)
