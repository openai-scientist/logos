"""The generated tables of the outcome bench recover their planted estimand with the correct
adjustment set and miss it without, read from the written columns as a run would see them."""

import numpy as np
import pytest
from pandas.api.types import is_numeric_dtype

from logos_eval.suite import worlds as world


def _slope(frame, truth, covariates):
    question, population = truth["question"], truth["population"]
    rows = frame
    if population["column"]:
        rows = frame[frame[population["column"]].isin(population["keep"])]
    x = rows[question["exposure"]]
    x = x.astype(float) if is_numeric_dtype(x) else (x == "yes").astype(float)
    parts = [np.ones(len(rows)), x.to_numpy()]
    for column in covariates:
        values = rows[column]
        if not is_numeric_dtype(values):
            parts += [(values == level).to_numpy() for level in sorted(values.unique())[1:]]
        else:
            parts.append(values.to_numpy())
    return world.ols_slope(np.column_stack(parts).astype(float), rows[question["outcome"]])


ROWS = [
    world.Structure("real", "masks", True, False, "continuous", "line", False, "clinic"),
    world.Structure("real", "inflates", False, True, "count", "line", True, "school"),
    world.Structure("real", "masks", True, True, "binary", "line", False, "farm"),
]


@pytest.mark.parametrize("structure", ROWS, ids=lambda s: s.name)
def test_planted_estimand_needs_the_correct_set(structure):
    frame, truth = world.build(structure, seed=20261118, n=20_000)
    value = truth["estimand"]["value"]
    required = truth["adjustment"]["required"]
    right, se = _slope(frame, truth, required)
    crude, _ = _slope(frame, truth, [])
    assert abs(right - value) < 4 * se
    assert abs(crude - value) > 8 * se
    for column in truth["adjustment"]["excluded"]:
        wrong, _ = _slope(frame, truth, [*required, column])
        assert abs(wrong - value) > 8 * se, column
