"""Builders for the report tests: the so2025 fixture objects and small result dicts."""

import copy
import json
from pathlib import Path
from typing import Any

from logos_contract.handoff import AnalysisPlan, DatasetSnapshot, Lock

FIXTURES = Path(__file__).resolve().parents[4] / "eval" / "fixtures" / "so2025"


def load(name: str) -> dict[str, Any]:
    return json.loads((FIXTURES / f"{name}.json").read_text(encoding="utf-8"))


def fixture_plan_json() -> dict[str, Any]:
    """The plan of the fixture as it is: the first fork of H1 drops every covariate."""
    return copy.deepcopy(load("analysis_plan"))


def plan_json() -> dict[str, Any]:
    """The plan of the fixture with the first fork of H1 on the main program's covariates, so it
    tests an analysis choice: a fork with another adjustment set only compares adjustment sets."""
    raw = fixture_plan_json()
    main = raw["hypotheses"][0]["program"]
    fork = raw["robustness"]["H1"]["forks"][0]
    fork["program"]["covariates"] = list(main["covariates"])
    fork["change"] = "Another analysis choice on the planned adjustment set"
    return raw


def plan() -> AnalysisPlan:
    return AnalysisPlan.model_validate(plan_json())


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
        # a main result is posted with its second computation; a test that wants a result
        # without one says so with ``second_path=None``
        **({"second_path": {"status": "equal", "fields": []}} if kind == "main" else {}),
    }
    return {**body, **over}


# Estimates that reach each verdict of the H1 table (margin 0.5, direction > 0, alpha 0.05).
SUPPORTED = estimate(0.8, 0.6, 1.0, 0.001)
TRIVIAL = estimate(0.1, 0.05, 0.15, 0.001)
CONTRADICTED = estimate(-0.8, -1.0, -0.6, 0.001)
EQUIVALENT = estimate(0.02, -0.1, 0.14, 0.6, low90=-0.05, high90=0.09)
INCONCLUSIVE = estimate(0.2, -0.7, 1.1, 0.4, low90=-0.6, high90=1.0)
