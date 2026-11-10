import numpy as np
import pandas as pd
import pytest
from logos_contract.jobs import TableAsk, TableCall

from logos_tables.firewall import answer_screened
from logos_tables.ops import OPS
from logos_tables.relations import UNKNOWN_COLUMN
from logos_tables.split import CONFIRMATION, split_labels

SHA = "ab" * 32


def icc(frame: pd.DataFrame, column: str = "y", kind: str = "numeric", **more) -> dict:
    args = {"column": {"name": column, "kind": kind}, "unit": "unit", "max_levels": 10, **more}
    return OPS["unit_icc"](frame, args)["unit_icc"]


def simulated(units: int, size: int, share: float, seed: int = 1) -> pd.DataFrame:
    """Rows that share ``share`` of their variance within a unit."""
    rng = np.random.default_rng(seed)
    unit = np.repeat(np.arange(units), size)
    y = np.sqrt(share) * np.repeat(rng.normal(size=units), size)
    return pd.DataFrame({"unit": unit, "y": y + np.sqrt(1 - share) * rng.normal(size=len(unit))})


def test_equal_units_match_the_analysis_of_variance_written_out():
    # three units of two rows: unit means 2, 3, 7 around 4 give MSB = 28 / 2 = 14; the rows lie
    # 1 from their unit mean, so MSW = 6 / 3 = 2; n0 = 2 and the share is (14 - 2) / (14 + 2)
    frame = pd.DataFrame({"unit": list("aabbcc"), "y": [1, 3, 2, 4, 6, 8]})
    found = icc(frame)
    assert (found["n_units"], found["n_rows"]) == (3, 6)
    assert found["icc"] == pytest.approx(0.75, abs=1e-6)


def test_units_of_unequal_size_match_the_adjusted_estimator_written_out():
    # units of 2 and 3 rows: means 2 and 6 around 4.4, MSB = 19.2, MSW = 10 / 3 and
    # n0 = (5 - 13 / 5) / 1 = 2.4, so the share is (19.2 - 10 / 3) / (19.2 + 1.4 * 10 / 3)
    frame = pd.DataFrame({"unit": list("aabbb"), "y": [1, 3, 4, 6, 8]})
    assert icc(frame)["icc"] == pytest.approx(0.664804, abs=1e-6)


def test_a_simulated_share_of_0_6_is_found():
    assert icc(simulated(2000, 4, 0.6))["icc"] == pytest.approx(0.6, abs=0.03)
    assert icc(simulated(2000, 4, 0.0, seed=2))["icc"] == pytest.approx(0.0, abs=0.03)


def test_a_column_fixed_within_every_unit_has_the_share_one():
    frame = simulated(50, 3, 0.5)
    frame["group"] = np.where(frame["unit"] % 2 == 0, "a", "b")
    assert icc(frame, "group", "categorical")["icc"] == pytest.approx(1.0)
    frame["flip"] = np.where(frame.index % 2 == 0, "a", "b")  # alternates inside each unit
    assert icc(frame, "flip", "categorical")["icc"] == 0.0  # a negative share is reported as zero


def test_only_the_rows_a_release_may_read_count():
    frame = simulated(300, 2, 0.3)
    rows = {
        "seed_sha256": SHA,
        "fractions": {"exploration": 0.5, "confirmation": 0.5},
        "unit_column": "unit",
        "parts": ["exploration"],
    }
    labels = split_labels(len(frame), SHA, rows["fractions"], frame["unit"], frame)
    found = icc(frame, rows=rows)
    assert found["n_rows"] == int((labels != CONFIRMATION).sum()) < len(frame)
    assert found["n_units"] == frame["unit"][labels != CONFIRMATION].nunique()


def test_a_table_that_cannot_give_a_share_says_why():
    one_each = pd.DataFrame({"unit": list("abcd"), "y": [1, 2, 3, 4]})
    assert icc(one_each)["reason"] == "too_few_rows" and "icc" not in icc(one_each)
    flat = pd.DataFrame({"unit": list("aabb"), "y": [5, 5, 5, 5]})
    assert icc(flat)["reason"] == "constant"
    many = pd.DataFrame({"unit": list("aabb"), "y": list("wxyz")})
    assert icc(many, kind="categorical", max_levels=3)["reason"] == "many_levels"
    assert OPS["unit_icc"](one_each, {**_args(), "unit": "absent"}) == {"error": UNKNOWN_COLUMN}


def _args() -> dict:
    return {"column": {"name": "y", "kind": "numeric"}, "unit": "unit", "max_levels": 10}


def test_the_answer_passes_the_output_firewall():
    frame = simulated(40, 3, 0.4)
    ask = TableAsk(filename="t.csv", calls=[TableCall(op="unit_icc", args=_args())])
    (screened,) = answer_screened(frame, ask)
    assert set(screened["unit_icc"]) == {"column", "unit", "n_units", "n_rows", "icc"}
