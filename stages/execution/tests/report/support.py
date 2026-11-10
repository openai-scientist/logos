"""Builders for the report tests: the so2025 fixture objects and small result dicts."""

import copy
import json
from pathlib import Path
from typing import Any

from logos_contract.handoff import AnalysisPlan, DatasetSnapshot, Lock

FIXTURES = Path(__file__).resolve().parents[4] / "eval" / "fixtures" / "so2025"


def load(name: str) -> dict[str, Any]:
    return json.loads((FIXTURES / f"{name}.json").read_text(encoding="utf-8"))


def plan_json() -> dict[str, Any]:
    return copy.deepcopy(load("analysis_plan"))


def plan() -> AnalysisPlan:
    return AnalysisPlan.model_validate(load("analysis_plan"))


def snapshot() -> DatasetSnapshot:
    return DatasetSnapshot.model_validate(load("dataset_snapshot"))


def lock() -> Lock:
    return Lock.model_validate(load("lock"))


def estimate(value, low, high, p, low90=None, high90=None, metric="linear_coefficient") -> dict:
    return {
        "metric": metric,
        "value": value,
        "ci_low": low,
        "ci_high": high,
        "ci90_low": low if low90 is None else low90,
        "ci90_high": high if high90 is None else high90,
        "p_value": p,
        "n_used": 1000,
        "min_cell": 100,
        "residual_df": 990,
    }


def result(
    experiment_id: str,
    hypothesis_id: str,
    est: dict | None,
    kind: str = "main",
    **over: Any,
) -> dict[str, Any]:
    body = {
        "experiment_id": experiment_id,
        "hypothesis_id": hypothesis_id,
        "kind": kind,
        "estimate": est,
        "not_computed": None if est is not None else "the model did not converge",
        "fallback": None,
        "diagnostics": [],
        "permutation_p": None,
        "outcome_sd": 2.0,
        "n_used": 1000,
        "seconds": 1.0,
    }
    return {**body, **over}


# Estimates that reach each verdict of the H1 table (margin 0.5, direction > 0, alpha 0.05).
SUPPORTED = estimate(0.8, 0.6, 1.0, 0.001)
TRIVIAL = estimate(0.1, 0.05, 0.15, 0.001)
CONTRADICTED = estimate(-0.8, -1.0, -0.6, 0.001)
EQUIVALENT = estimate(0.02, -0.1, 0.14, 0.6, low90=-0.05, high90=0.09)
INCONCLUSIVE = estimate(0.2, -0.7, 1.1, 0.4, low90=-0.6, high90=1.0)
