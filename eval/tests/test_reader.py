"""The reading of a report: what counts as an effect missed."""

from types import SimpleNamespace

import pandas as pd
import pytest

from logos_eval import reader

KEY = SimpleNamespace(
    body={"answerable": True, "spec": {"question": {"smallest": 250.0, "direction": "better"},
                                       "outcome": {"column": "price"}}},
    if_first=pd.DataFrame({"mean": [1700.0, 2700.0]}),
    if_second=pd.DataFrame({"mean": [1000.0, 2000.0]}),
)  # fmt: skip


@pytest.mark.parametrize(
    ("answer", "interval", "verdict"),
    [
        ("inconclusive", [635, 728], "found_not_claimed"),  # run 1222-070443-442e
        ("inconclusive", [-40, 900], "missed"),
        ("inconclusive", [-900, -200], "missed"),
        ("inconclusive", None, "missed"),
        ("yes", [635, 728], "right"),
        ("no", [635, 728], "wrong"),
    ],
)
def test_an_effect_measured_but_not_claimed_is_not_an_effect_missed(answer, interval, verdict):
    assert reader.judged(answer, KEY, interval) == verdict
