"""The columns a rival test may not add as a covariate: the exposure and the outcome of the main
program, and the columns its transforms read to make them."""

import pytest
from logos_contract.artifacts import Transform

from logos_execution.rivals import barred_columns
from tests.data.builders import program

SCORE = [Transform(kind="scale_mean", variables=["G3"], into="G3_score")]
CHAIN = [
    Transform(kind="reverse", variables=["sat"], into="sat_reversed"),
    Transform(kind="zscore", variables=["sat_reversed"], into="sat_score"),
]
SUM = [Transform(kind="scale_sum", variables=["a", "b"], into="load")]


@pytest.mark.parametrize(
    ("changes", "barred"),
    [
        ({"outcome": ["y"], "exposure": ["group"]}, {"y", "group"}),
        ({"outcome": ["G3_score"], "transforms": SCORE}, {"G3_score", "G3", "group"}),
        ({"outcome": ["sat_score"], "transforms": CHAIN}, {"sat_score", "sat", "group"}),
        ({"exposure": ["load"], "transforms": SUM}, {"load", "a", "b", "y"}),
    ],
    ids=["no transform", "one column", "a chain", "exposure from a scale"],
)
def test_the_source_columns_of_a_transformed_outcome_or_exposure_are_barred(changes, barred):
    assert barred_columns(program(**changes)) == barred
