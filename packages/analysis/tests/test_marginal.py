"""The average marginal effect of a logistic regression, held to ``marginal_freedman_reference.R``
(base R: glm and a written-out delta method) and, for a numeric exposure, to ``statsmodels``
``get_margeff``."""

import json
from pathlib import Path

import pandas as pd
import pytest
from logos_contract.artifacts import IndexedExperiment

from logos_analysis.marginal import average_marginal_effect
from logos_analysis.registry import Analysis

FIXTURES = Path(__file__).parent / "fixtures"
REFERENCE = json.loads((FIXTURES / "marginal_freedman_reference.json").read_text())
DATA = pd.read_csv(FIXTURES / "marginal_freedman_reference.csv", dtype=str, keep_default_na=False)
MARGINAL = [name for name in REFERENCE["expected"] if name.startswith("ame_")]


def _analysis(name: str, **changes) -> Analysis:
    spec = REFERENCE["specs"][name]
    block = DATA[DATA.scenario == name].reset_index(drop=True)
    variables = [spec["outcome"], spec["exposure"], *spec["covariates"]]
    frame = pd.DataFrame(
        {c: block[c].astype(float) if c in spec["numeric"] else block[c] for c in variables}
    )
    row = IndexedExperiment(
        experiment_id="A1",
        type="analysis",
        hypothesis_ids=["H1"],
        datasets=["D1"],
        baselines=[],
        metrics=[],
        controls=[],
        plan_section="## A1",
        family=spec["family"],
        exposure=[spec["exposure"]],
        outcome=[spec["outcome"]],
        covariates=spec["covariates"],
        event_level=spec.get("event_level"),
        reference_level=spec.get("reference_level"),
    )
    return Analysis(row=row.model_copy(update=changes), frame=frame, levels={}, seed=1)


@pytest.mark.parametrize("name", MARGINAL)
def test_the_marginal_effect_matches_r(name):
    expected = REFERENCE["expected"][name]
    found = average_marginal_effect(_analysis(name))
    assert found.kind == REFERENCE["specs"][name]["kind"]
    assert found.value == pytest.approx(expected["estimate"], abs=1e-6)
    assert found.se == pytest.approx(expected["se"], abs=1e-6)
    assert found.ci_low == pytest.approx(expected["ci_low"], abs=1e-6)
    assert found.ci_high == pytest.approx(expected["ci_high"], abs=1e-6)
    assert found.p_value == pytest.approx(expected["p"], abs=1e-6)
    assert found.n_used == expected["n"]


def test_a_plan_asking_the_standardized_risk_difference_gets_the_marginal_effect():
    """A design plan that adjusts a comparison of two groups estimates the standardized risk
    difference: its program asks the logistic regression for the average marginal effect (the
    R reference above), and a program that does not ask still gets the log odds ratio."""
    from logos_analysis.registry import estimate

    name = "ame_factor"
    expected = REFERENCE["expected"][name]
    found = estimate(_analysis(name, metric="standardized_risk_difference"))
    assert found.metric == "standardized_risk_difference"
    assert found.value == pytest.approx(expected["estimate"], abs=1e-6)
    assert found.ci_low == pytest.approx(expected["ci_low"], abs=1e-6)
    assert found.ci_high == pytest.approx(expected["ci_high"], abs=1e-6)
    assert found.n_used == expected["n"]
    assert estimate(_analysis(name)).metric == "log_odds_ratio"
