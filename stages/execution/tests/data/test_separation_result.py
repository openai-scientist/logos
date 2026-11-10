"""A program whose fit separates on a rare covariate level reports the merge the plan registered,
and a program with no registered branch keeps the reason as before."""

import numpy as np
import pandas as pd

from logos_execution.data.results import program_result
from tests.data.builders import card, program, variable

N = 400
ALL = np.ones(N, dtype=bool)
CARD = card(
    variable("x", 0, "scale"),
    variable("event", 1, "nominal", ("No", "Yes")),
    variable("site", 2, "nominal", ("a", "b", "rare", "small")),
)
PROGRAM = program(
    family="logistic_regression",
    outcome=["event"],
    exposure=["x"],
    covariates=["site"],
    reference_level=None,
    event_level="Yes",
)


def _table() -> pd.DataFrame:
    rng = np.random.default_rng(5)
    event = np.where(rng.random(N) < 0.5, "Yes", "No")
    site = np.where(rng.random(N) < 0.5, "a", "b").astype(object)
    site[:6], event[:6] = "rare", "No"  # no event in this level: its coefficient separates
    site[6:12], event[6:12] = "small", np.array(["No", "Yes"] * 3)
    return pd.DataFrame({"x": rng.normal(size=N).round(3), "event": event, "site": site})


def test_a_registered_branch_merges_the_rare_levels_and_names_the_covariate():
    result = program_result(PROGRAM, CARD, _table(), ALL, 3, 0, merge_rare_below=10)
    assert result["estimate"] is not None and result["fallback"] is None
    assert result["separation_merged"] == ["site"]


def test_a_plan_without_the_branch_keeps_the_separation():
    result = program_result(PROGRAM, CARD, _table(), ALL, 3, 0)
    assert result["not_computed"] == "separation" and "separation_merged" not in result
