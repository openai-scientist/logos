"""What the rows of a design computation hold when Data's outcome is not the plan's."""

import io
from types import SimpleNamespace as Of

import pandas as pd
import pytest
from logos_dataset.rebuild import table_bytes

from management.workspace.design.compute import open_to, rows_for


def _columns(outcomes):
    rows = pd.DataFrame({"age": [1, 2], "spend": [3.0, 4.0], "churn": [0, 1]})
    given = rows_for({"outcome": "churn", "table": table_bytes(rows)}, outcomes)
    return list(pd.read_parquet(io.BytesIO(given["table"])).columns)


def test_only_the_outcome_a_plan_studies_stays_in_the_rows():
    assert _columns({"spend"}) == ["age", "spend"]
    assert _columns({"churn"}) == _columns({"churn", "spend"}) == ["age", "spend", "churn"]


@pytest.mark.parametrize(
    ("kept_aside", "read_under", "allowed"),
    [
        (["seal-1"], ["seal-1"], True),
        (["seal-1"], ["seal-2"], False),  # another division: some may be rows the plan keeps
        ([None], ["seal-0"], True),  # the study keeps no row aside: every row is open
        ([None, "seal-1"], ["seal-0"], False),
        (["seal-1"], [], False),  # a read nobody recorded
        ([None], [], False),
    ],
)
def test_a_plan_computes_on_rows_no_plan_keeps_for_the_final_check(kept_aside, read_under, allowed):
    """Runs 1228-141911, 141938, 142003 and 141820: with no row aside, every call was refused."""
    plans = [Of(data=Of(sealed=s and Of(id=s))) for s in kept_aside]
    assert open_to([Of(seal=s) for s in read_under], plans) is allowed
