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
