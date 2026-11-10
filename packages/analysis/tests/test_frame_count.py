"""A count is a number in the frame: it enters a regression as one numeric column, not as groups."""

import numpy as np
import pandas as pd
from logos_contract.artifacts import Summary, Variable

from logos_analysis.frame import build_analysis
from tests.helpers import experiment, make_card

N = 60


def _card(measure: str):
    def column(name, position, kind):
        return Variable(
            name=name,
            position=position,
            type="numeric",
            measure=kind,
            measure_source="code",
            summary=Summary(n_valid=N, n_missing=0),
        )

    variables = [column("commits", 0, measure), column("y", 1, "scale")]
    return make_card("0" * 64, n_rows=N).model_copy(update={"variables": variables})


def _frame(measure: str) -> pd.DataFrame:
    table = pd.DataFrame(
        {"commits": [i % 30 for i in range(N)], "y": [(i * 7 % 13) * 0.5 for i in range(N)]}
    )
    row = experiment(
        family="linear_regression",
        outcome=["y"],
        exposure=["commits"],
        covariates=[],
        reference_level=None,
        rows="all",
    )
    analysis = build_analysis(table, _card(measure), row, np.ones(N, dtype=bool), seed=1)
    return analysis.frame


def test_a_count_exposure_is_one_numeric_column_like_a_scale():
    counted, scaled = _frame("count"), _frame("scale")
    assert pd.api.types.is_float_dtype(counted["commits"])
    pd.testing.assert_frame_equal(counted, scaled)


def test_a_nominal_exposure_of_the_same_numbers_is_not_numeric():
    # positive control: the comparison above can tell a numeric column from groups
    assert not pd.api.types.is_float_dtype(_frame("nominal")["commits"])
