"""The second path leaves out the rows of a covariate level that holds one outcome level, as the
maximum likelihood fit does in the limit, and agrees with R's glm on the other rows. The data and
the R values are the analysis package's reference (``separation_level_reference.R``)."""

from pathlib import Path

import pandas as pd
import pytest

from logos_recompute.core import TOLERANCE, Unproven, logistic_regression

FIXTURES = Path(__file__).parents[2] / "analysis" / "tests" / "fixtures"
DATA = pd.read_csv(FIXTURES / "separation_level_reference.csv", keep_default_na=False)
EXPECTED = pd.read_csv(FIXTURES / "separation_level_expected.csv")
PROGRAM = {
    "exposure": ["x"],
    "outcome": ["y"],
    "covariates": ["c1", "c2", "c3"],
    "event_level": "yes",
    "alpha": 0.05,
}


def _frame(name: str) -> pd.DataFrame:
    return DATA[DATA.scenario == name].drop(columns="scenario").reset_index(drop=True)


@pytest.mark.parametrize("name", ["level_all_no", "reference_all_yes", "chain"])
def test_the_second_path_is_glm_on_the_rows_that_inform_it(name):
    ours = logistic_regression(_frame(name), PROGRAM)
    r = EXPECTED[(EXPECTED.scenario == name) & (EXPECTED.fit == "subset")].iloc[0]
    assert ours["value"] == pytest.approx(r["estimate"], rel=TOLERANCE["logistic_regression"])
    assert ours["ci_low"] == pytest.approx(r["ci_low"], rel=TOLERANCE["logistic_regression"])
    assert ours["n_used"] == r["n_used"] < len(_frame(name))


def test_a_fit_with_no_categorical_covariate_keeps_every_row():
    # positive control: nothing is left out when no level can separate
    numeric = logistic_regression(_frame("chain"), {**PROGRAM, "covariates": ["c1"]})
    assert numeric["n_used"] == len(_frame("chain"))


def test_a_covariate_that_decides_the_outcome_leaves_nothing_to_fit():
    frame = _frame("level_all_no").assign(c3=lambda f: f["y"].map({"yes": "p", "no": "r"}))
    with pytest.raises(Unproven):
        logistic_regression(frame, PROGRAM)
