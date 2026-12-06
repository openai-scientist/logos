import numpy as np
import pandas as pd

from logos_tables.screening import CHECKS, screening
from tests.screening_args import build

RELATION = [c.id for c in CHECKS if not c.reads_outcome and not c.own_column]


def related_table() -> pd.DataFrame:
    """A table in which the outcome y is tied to every other column by construction: other columns
    reproduce it, a mask follows it, an exposure is decided by it, and it steps along the file."""
    rng = np.random.default_rng(21)
    n = 900
    x = rng.normal(size=n)
    w = rng.normal(size=n) + np.where(np.arange(n) < n / 2, 0.0, 2.0)
    y = x + w
    frame = pd.DataFrame({"x": x, "w": w, "y": y, "t": (y > 1).astype(float)})
    frame["z"] = rng.normal(size=n)
    frame.loc[y > 1.5, "z"] = np.nan
    frame.loc[frame.index[:40], "y"] = np.nan
    return frame


def related_call(**more) -> dict:
    return build(
        numeric=["x", "w", "y", "t", "z"],
        positivity=[{"exposure": "t", "covariates": ["y", "x"]}],
        missing_share_max=0.5,
        **more,
    )


def findings(frame: pd.DataFrame, call: dict, ids) -> list[dict]:
    answer = screening(frame, call)["screening"]
    return [f for f in answer["findings"] if f["check_id"] in ids]


def test_the_missing_share_of_an_outcome_leaves_no_value_of_it():
    frame = pd.DataFrame({"y": [1.0, 2.0, 3.0, np.nan, np.nan, np.nan] * 40})
    call = build(numeric=["y"], outcomes=["y"], missing_share_max=0.4, min_cell=5)
    [hit] = findings(frame, call, ["value_completeness"])
    assert hit["counts"] == {"n_missing": 120, "n_rows": 240}
    assert hit["statistic"] == {"name": "missing_share", "value": 0.5}


def test_no_relation_check_changes_when_the_values_of_an_outcome_change():
    frame = related_table()
    rng = np.random.default_rng(22)
    filled = frame["y"].notna()
    other = frame.copy()
    other.loc[filled, "y"] = rng.permutation(frame.loc[filled, "y"].to_numpy()) * -7 + 3
    call = related_call(outcomes=["y"])
    assert findings(frame, call, RELATION) == findings(other, call, RELATION)
