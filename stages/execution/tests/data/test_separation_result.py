"""A program whose fit still separates on rare covariate levels reports the merge the plan
registered, and a program with no registered branch keeps the reason as before.

A logistic fit of independent rows leaves out the rows of a level whose rows hold one outcome
level, so one such level next to other informative levels no longer separates. The fit still
separates, and the merge still answers it, in two cases each test runs:

- ``independent``: every level but the reference holds one outcome level (``r1`` no event,
  ``r2`` only events), so leaving them out leaves the covariate one level; merged, the two rare
  levels hold both outcome levels.
- ``survey``: a survey design (weights of 1 here) keeps every row, so a level with no event
  separates as before."""

import numpy as np
import pandas as pd
import pytest
from logos_contract.artifacts.dataset import SurveyDesign

from logos_execution.data.results import program_result
from tests.data.builders import card, program, variable

N = 400
ALL = np.ones(N, dtype=bool)
CARD = card(
    variable("x", 0, "scale"),
    variable("event", 1, "nominal", ("No", "Yes")),
    variable("site", 2, "nominal", ("a", "b", "rare", "small")),
)
WEIGHTED = CARD.model_copy(
    update={
        "variables": [*CARD.variables, variable("w", 3, "scale")],
        "design": SurveyDesign(weight="w"),
    }
)
OPPOSITE = card(
    variable("x", 0, "scale"),
    variable("event", 1, "nominal", ("No", "Yes")),
    variable("site", 2, "nominal", ("a", "r1", "r2")),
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
    x = rng.normal(size=N).round(3)
    return pd.DataFrame({"x": x, "event": event, "site": site, "w": np.ones(N)})


def _opposite() -> pd.DataFrame:
    rng = np.random.default_rng(5)
    event = np.where(rng.random(N) < 0.5, "Yes", "No")
    site = np.array(["a"] * N, dtype=object)
    site[:6], event[:6] = "r1", "No"
    site[6:12], event[6:12] = "r2", "Yes"
    return pd.DataFrame({"x": rng.normal(size=N).round(3), "event": event, "site": site})


CASES = {"independent": (OPPOSITE, _opposite), "survey": (WEIGHTED, _table)}


@pytest.mark.parametrize("case", list(CASES))
def test_a_registered_branch_merges_the_rare_levels_and_names_the_covariate(case):
    data_card, table = CASES[case]
    result = program_result(PROGRAM, data_card, table(), ALL, 3, 0, merge_rare_below=10)
    assert result["estimate"] is not None and result["fallback"] is None
    assert result["separation_merged"] == ["site"]


@pytest.mark.parametrize("case", list(CASES))
def test_a_plan_without_the_branch_keeps_the_separation(case):
    # the positive control of the test above: the same table separates without the merge
    data_card, table = CASES[case]
    result = program_result(PROGRAM, data_card, table(), ALL, 3, 0)
    assert result["not_computed"] == "separation" and "separation_merged" not in result


def test_independent_rows_leave_out_the_level_that_separates_and_merge_nothing():
    # control: the same table on a survey design separates (``survey`` above)
    result = program_result(PROGRAM, CARD, _table(), ALL, 3, 0, merge_rare_below=10)
    assert result["estimate"] is not None and "separation_merged" not in result
    assert result["n_used"] == N - 6
