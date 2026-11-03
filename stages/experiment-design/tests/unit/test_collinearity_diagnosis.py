"""run_diagnosis states the power the real exposure-covariate structure leaves."""

import numpy as np
import pandas as pd
import pytest
from logos_engine.harness import Actor

from logos_experiment_design.workspace import mapping, put
from tests.support import world
from tests.support.world import call

PROGRAM = {
    "alpha": 0.05,
    "baselines": [],
    "compute_budget": None,
    "controls": [],
    "covariates": ["OrgSize"],
    "datasets": ["primary"],
    "event_level": None,
    "experiment_id": "H1-main",
    "exposure": ["WorkExp"],
    "fallbacks": [],
    "family": "linear_regression",
    "hypothesis_ids": ["H1"],
    "method": None,
    "metric": None,
    "metrics": [],
    "missing_data": "complete_case",
    "outcome": ["JobSat"],
    "plan_section": "Hypothesis H1",
    "population": [],
    "reference_level": None,
    "role": "primary",
    "rows": "confirmation",
    "seeds": None,
    "sesoi": 0.05,
    "sesoi_source": "a convention",
    "transforms": [],
    "type": "analysis",
}
RULE = {
    "alpha": 0.05,
    "direction": "> 0",
    "metric": "linear_coefficient",
    "sesoi": 0.05,
    "sesoi_source": "a convention",
    "sesoi_source_kind": "convention",
    "label": "confirmatory",
    "label_reason": "before the diagnosis",
}


def frame(seed=4):
    """Years of experience are their level's mean plus noise: size of the organisation explains
    70% of them, but not by the rank of the level codes."""
    rng = np.random.default_rng(seed)
    n = world.N_ROWS
    size = rng.choice(["Medium", "Large", "Small"], n, p=[0.4, 0.3, 0.3])
    means = {"Medium": 0.0, "Large": 10.0, "Small": 0.0}
    experience = np.array([means[s] for s in size]) + rng.normal(0, 3, n)
    satisfaction = 6 + 0.05 * experience + rng.normal(0, 1.5, n)
    return pd.DataFrame(
        {"WorkExp": experience.round(2), "OrgSize": size, "JobSat": satisfaction.round(2)}
    )


def diagnose(tmp_path, table):
    ctx, ws = world.world(tmp_path, frame=table, settings={"power_reps": 40, "min_power": 0.5})
    put(ws, "programs", {"H1": PROGRAM}, Actor.code)
    put(ws, "decision_rules", {"H1": RULE}, Actor.code)
    shown = call(ctx, ws, "run_diagnosis", hypothesis_ids=["H1"])
    assert "error" not in shown, shown
    return shown, mapping(ws, "diagnosis")["H1"]


def test_the_power_is_taken_down_by_the_exposure_structure_the_twin_lacks(tmp_path):
    table = frame()
    shown, entry = diagnose(tmp_path, table)
    between = table.groupby("OrgSize")["WorkExp"].transform("mean")
    eta2 = (
        ((between - table["WorkExp"].mean()) ** 2).sum() / table["WorkExp"].var(ddof=0) / len(table)
    )
    found = entry["collinearity"]
    assert found["r2_release"] == pytest.approx(eta2, abs=0.05)  # independent: between-level share
    assert found["r2_twin"] < 0.7 * found["r2_release"]
    ratio = (1 - found["r2_twin"]) / (1 - found["r2_release"])
    assert found["variance_ratio"] == pytest.approx(ratio) and ratio > 1.5
    power = entry["power"]
    assert power["twin_value"] > power["value"]  # the twin's own power is kept beside it
    assert shown["diagnosed"]["H1"]["power"] == round(power["value"], 3)
    assert any("variance" in note for note in entry["notes"])


def test_a_covariate_the_exposure_does_not_depend_on_leaves_the_twin_power(tmp_path):
    table = frame().assign(OrgSize=lambda t: np.random.default_rng(2).permutation(t["OrgSize"]))
    _, entry = diagnose(tmp_path, table)
    assert entry["collinearity"]["variance_ratio"] < 1.2
    assert entry["power"]["value"] == pytest.approx(
        entry["power"].get("twin_value", entry["power"]["value"]), abs=0.15
    )
