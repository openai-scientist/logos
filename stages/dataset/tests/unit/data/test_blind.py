import numpy as np
import pandas as pd

from logos_dataset.data.blind import leakage_flags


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
