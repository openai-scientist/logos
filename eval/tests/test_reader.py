"""The reading of a report, judged by the one rule (``truth.judge``)."""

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
        ("inconclusive", [635, 728], "right_but_open"),  # run 1222-070443-442e
        ("inconclusive", [-900, -200], "right_side_wrong_size"),
        ("inconclusive", None, "no_interval"),
        ("yes", [635, 728], "right"),
        ("yes", [720, 800], "right_side_wrong_size"),
        ("no", [635, 728], "wrong"),
    ],
)
def test_an_answer_is_judged_with_the_interval_the_report_quotes(answer, interval, verdict):
    assert reader.judged(answer, KEY, quoted=interval) == verdict


def test_a_share_is_quoted_in_points_and_an_interval_handed_in_comes_first():
    key = SimpleNamespace(
        body={"answerable": True, "spec": {"question": {"smallest": 0.06, "direction": "better"},
                                           "outcome": {"positive": "1"}}},
        if_first=pd.DataFrame({"p:1": [0.45, 0.55]}), if_second=pd.DataFrame({"p:1": [0.3, 0.3]}),
    )  # fmt: skip
    assert reader.judged("yes", key, quoted=[16.6, 24.2]) == "right"
    assert reader.judged("yes", key, [0.25, 0.3], [16.6, 24.2]) == "right_side_wrong_size"
