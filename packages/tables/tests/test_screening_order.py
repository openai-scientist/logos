import numpy as np
import pandas as pd

from logos_tables.screening import screening
from tests.screening_args import build


def _frame(n=400, seed=2):
    rng = np.random.default_rng(seed)
    outcome = rng.normal(size=n)
    return pd.DataFrame(
        {
            "y": outcome,
            "linked": 0.8 * outcome + rng.normal(size=n) * 0.7,  # about 0.75 against y
            "copy": outcome * 3 + 1,
            "alone": rng.normal(size=n),
        }
    )


def _pairs(frame, check_id, **more):
    call = build(numeric=list(frame.columns), outcomes=["y"], **more)
    answer = screening(frame, call)["screening"]
    return [f["columns"] for f in answer["findings"] if f["check_id"] == check_id]


def test_a_column_closely_linked_to_the_outcome_is_named_as_of_unconfirmed_order():
    assert _pairs(_frame(), "order_unconfirmed") == [["y", "linked"]]


def test_a_finding_carries_no_association():
    frame = _frame()
    call = build(numeric=list(frame.columns), outcomes=["y"])
    findings = screening(frame, call)["screening"]["findings"]
    named = [f for f in findings if f["check_id"] == "order_unconfirmed"]
    assert named and all(not f.get("statistic") and not f["counts"] for f in named)
