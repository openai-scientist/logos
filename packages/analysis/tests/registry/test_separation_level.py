"""A logistic regression whose categorical covariate has a level that holds one outcome level,
against R (``separation_level_reference.R``).

The level's coefficient has no finite value, so the fit leaves the level's rows out: the exposure
estimate is then glm's on the other rows, and glm on every row reaches the same estimate and
standard error (both to 1e-6, with glm run to a tight tolerance)."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from logos_analysis.registry import Analysis, NotComputedError, estimate
from logos_analysis.registry.regression import informative_rows
from tests.helpers import experiment

FIXTURES = Path(__file__).parent.parent / "fixtures"
DATA = pd.read_csv(FIXTURES / "separation_level_reference.csv", dtype=str, keep_default_na=False)
EXPECTED = pd.read_csv(FIXTURES / "separation_level_expected.csv")
LEVELS = {"y": ["no", "yes"], "c2": ["u", "v", "w", "z"], "c3": ["p", "q", "r"]}
SCENARIOS = ["level_all_no", "reference_all_yes", "chain"]


def _analysis(name: str, covariates=("c1", "c2", "c3")) -> Analysis:
    block = DATA[DATA.scenario == name]
    frame = pd.DataFrame(
        {
            "y": block["y"],
            "x": block["x"].astype(float),
            "c1": block["c1"].astype(float),
            "c2": block["c2"],
            "c3": block["c3"],
        }
    ).reset_index(drop=True)
    row = experiment(
        family="logistic_regression",
        outcome=["y"],
        exposure=["x"],
        covariates=list(covariates),
        reference_level=None,
        event_level="yes",
    )
    return Analysis(row, frame, LEVELS, 1)


def _r(name: str, fit: str) -> pd.Series:
    return EXPECTED[(EXPECTED.scenario == name) & (EXPECTED.fit == fit)].iloc[0]


@pytest.mark.parametrize("name", SCENARIOS)
def test_the_estimate_is_glm_on_the_rows_that_inform_it(name):
    ours, r = estimate(_analysis(name)), _r(name, "subset")
    for field in ("estimate", "se", "p_value", "ci_low", "ci_high", "ci90_low", "ci90_high"):
        value = ours.value if field == "estimate" else getattr(ours, field)
        assert value == pytest.approx(r[field], abs=1e-6), field
    assert ours.n_used == r["n_used"]


@pytest.mark.parametrize("name", SCENARIOS)
def test_glm_on_every_row_stops_at_the_same_estimate(name):
    ours, r = estimate(_analysis(name)), _r(name, "all")
    assert bool(r["converged"]) and r["n_used"] == len(_analysis(name).frame)
    assert ours.value == pytest.approx(r["estimate"], abs=1e-6)
    assert ours.se == pytest.approx(r["se"], abs=1e-6)


def test_only_the_levels_that_hold_one_outcome_level_lose_their_rows():
    kept = informative_rows(_analysis("chain")).frame
    assert "w" not in set(kept["c2"]) and "q" not in set(kept["c3"])  # q only after w is out
    assert len(kept) == _r("chain", "subset")["n_used"]
    # positive control: without a categorical covariate no row is left out
    numeric = _analysis("chain", covariates=("c1",))
    assert informative_rows(numeric) is numeric


def test_an_exposure_that_separates_has_no_estimate():
    analysis = _analysis("level_all_no")
    frame = analysis.frame.assign(y=np.where(analysis.frame["x"] > 0, "yes", "no"))
    with pytest.raises(NotComputedError) as failure:
        estimate(Analysis(analysis.row, frame, LEVELS, 1))
    assert failure.value.reason == "separation"
