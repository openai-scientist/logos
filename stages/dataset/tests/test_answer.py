"""The reading of an answer: which groups are small, what the summary says as a key, and a chart
that is honest and valid for a bar, a time line and a histogram."""

import pandas as pd
import pytest

from logos_dataset import answer


def _appointments() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "patient_ref": [f"p{i}" for i in range(8)],
            "appointments": [1, 1, 2, 2, 3, 4, 7, 12],
            "n": [400, 300, 120, 40, 12, 4, 3, 1],
        }
    )


@pytest.mark.parametrize(
    ("min_cell", "small"), [(5, ["4", "7", "12"]), (13, ["3", "4", "7", "12"])]
)
def test_a_distribution_of_counts_marks_only_the_groups_under_the_floor(min_cell, small):
    result = _appointments()[["appointments", "n"]]
    got = answer.read_answer(result, {}, 1000, {}, set(), min_cell)
    assert got["n_column"] == "n"
    assert got["small"] == small
    assert "small" in got["flags"]


def _draw(result, intent):
    reading = answer.read_answer(result, intent, len(result), {}, set(), 5)
    return answer.answer_chart(result, reading, intent, "title", len(result), "all")


def test_a_bar_chart_is_honest_and_valid():
    result = pd.DataFrame({"g": ["a", "b", "c"], "m": [1.0, 5.0, 3.0]})
    spec, problems = _draw(result, {"chart_type": "bar"})
    assert problems == []
    assert spec["mark"] == "bar"
    assert [(v["label"], v["value"]) for v in spec["data"]["values"]] == [
        ("a", 1.0), ("b", 5.0), ("c", 3.0),
    ]  # fmt: skip
