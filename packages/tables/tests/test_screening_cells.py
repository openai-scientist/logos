import numpy as np
import pandas as pd

from logos_tables.firewall import screened_call
from logos_tables.screening import screening
from tests.screening_args import build


def hits(check_id, frame, numeric=(), **more):
    args = build(numeric=list(numeric), **more)
    found = screening(frame, args)["screening"]["findings"]
    return {f["columns"][0]: f for f in found if f["check_id"] == check_id}


def _numbers(n=200):
    return list(np.random.default_rng(3).normal(50, 10, n).round(2))


def test_a_word_among_the_numbers_of_a_numeric_column_is_a_mixed_type():
    frame = pd.DataFrame({"x": _numbers(200) + ["see notes"] * 6})
    found = hits("mixed_types", frame, ["x"])["x"]
    assert found["counts"]["n_minority"] == 6
    assert found["statistic"]["name"] == "minority_share"
    assert "see notes" not in str(found)  # no cell leaves


def test_the_answer_with_these_findings_passes_the_output_firewall():
    frame = pd.DataFrame(
        {
            "x": _numbers(200) + [float("inf")] * 6 + ["see notes"] * 6,
            "level": ["alpha", "beta"] * 100
            + ["alp\x07ha"] * 6
            + ["x" * (400 + i) for i in range(6)],
        }
    )
    args = build(numeric=["x"])
    assert screened_call(frame, "screening", args) == screening(frame, args)
