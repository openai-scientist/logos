"""What the rows of a design computation hold when Data's outcome is not the plan's."""

import io

import pandas as pd
from logos_dataset.rebuild import table_bytes

from management.workspace.design.compute import rows_for


def _columns(outcomes):
    rows = pd.DataFrame({"age": [1, 2], "spend": [3.0, 4.0], "churn": [0, 1]})
    given = rows_for({"outcome": "churn", "table": table_bytes(rows)}, outcomes)
    return list(pd.read_parquet(io.BytesIO(given["table"])).columns)


def test_an_outcome_no_plan_studies_is_taken_out_of_the_rows():
    assert _columns({"spend"}) == ["age", "spend"]


def test_the_outcome_of_a_plan_stays_in_the_rows():
    assert _columns({"churn"}) == _columns({"churn", "spend"}) == ["age", "spend", "churn"]
