import numpy as np
import pandas as pd

from logos_tables.blind import leakage_flags


def test_flags_leaking_columns_without_values():
    rng = np.random.default_rng(0)
    y = rng.normal(size=300)
    frame = pd.DataFrame({"y": y, "copy": y * 3 + 1, "noise": rng.normal(size=300)})
    flags = leakage_flags(frame, "y", ["y", "copy", "noise"], 0.95)
    assert flags == [{"column": "copy", "flag": "near-perfect prediction: leakage suspect"}]


def test_categorical_pair_uses_cramers_v():
    frame = pd.DataFrame(
        {"o": list("abab" * 30), "same": list("xyxy" * 30), "n": list("xxyy" * 30)}
    )
    flags = leakage_flags(frame, "o", ["same", "n"], 0.95)
    assert [f["column"] for f in flags] == ["same"]


def test_a_table_read_as_text_is_typed_before_the_screen():
    rng = np.random.default_rng(1)
    y = rng.normal(50, 10, 300).round(3)
    frame = pd.DataFrame(
        {
            "y": y.astype(str),
            "twin": (y * 1.0).astype(str),
            "x": rng.normal(size=300).astype(str),
        }
    )
    flags = leakage_flags(frame, "y", ["twin", "x"], 0.95)
    assert [f["column"] for f in flags] == ["twin"]
    assert flags == leakage_flags(frame.astype(float), "y", ["twin", "x"], 0.95)


def test_a_text_column_that_is_not_all_numbers_stays_categorical():
    frame = pd.DataFrame({"o": list("abab" * 30), "same": list("xyxy" * 30)})
    assert [f["column"] for f in leakage_flags(frame, "o", ["same"], 0.95)] == ["same"]


def _scores(seed=3, n=1000):
    return np.random.default_rng(seed).uniform(0, 100, n).round(1)


def test_a_category_cut_from_a_numeric_outcome_is_a_leakage_suspect():
    score = _scores()
    letter = np.select([score >= 90, score >= 75, score >= 60], ["A", "B", "C"], "D")
    frame = pd.DataFrame({"score": score, "letter": letter})
    assert [f["column"] for f in leakage_flags(frame, "score", ["letter"], 0.95)] == ["letter"]
    # the screen is symmetric: a category outcome and the number it was cut from
    assert [f["column"] for f in leakage_flags(frame, "letter", ["score"], 0.95)] == ["score"]


def test_an_independent_category_is_no_suspect_of_a_numeric_outcome():
    rng = np.random.default_rng(4)
    frame = pd.DataFrame({"score": _scores(), "group": rng.choice(list("ABCD"), 1000)})
    assert leakage_flags(frame, "score", ["group"], 0.95) == []


def test_a_category_that_nests_in_the_bins_gives_a_full_association():
    score = np.arange(1000, dtype=float)
    frame = pd.DataFrame({"score": score, "half": np.where(score < 500, "lo", "hi")})
    assert [f["column"] for f in leakage_flags(frame, "score", ["half"], 0.99)] == ["half"]
