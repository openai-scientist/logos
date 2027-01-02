"""The rules between columns that code proposes from a table: found when planted, silent on a clean
table, and blind to the values of an outcome."""

import numpy as np
import pandas as pd

from logos_data.cross_rules import _name_words, cross_rule_candidates


def _ask(frame: pd.DataFrame, **overrides):
    base = {
        "anchors": list(frame.columns),
        "mask_only": [],
        "dates": [],
        "numeric": [],
        "categorical": [],
        "years": [],
        "unit_groups": {},
        "min_cell": 5,
        "min_rows": 30,
        "violation_max": 0.15,
        "gate_violation_max": 0.02,
        "conditional_violation_max": 0.02,
        "conditional_outside_max": 0.5,
        "sum_tolerance": 0.01,
        "start_age": 14,
        "max_per_family": 10,
    }
    return cross_rule_candidates(frame, **{**base, **overrides})


def _family(found, name):
    return [c for c in found if c["family"] == name]


def test_an_outcome_is_read_only_through_its_empty_cells():
    n = 1000
    job = np.array(["Student"] * 200 + ["Employed"] * 800)
    pay = np.full(n, np.nan)
    pay[200:] = 5.0
    pay[:3] = 9.0
    frame = pd.DataFrame(
        {"job": job, "pay": pay, "paid_total": pay, "part": pay / 2, "rest": pay / 2}
    )
    found = _ask(
        frame,
        anchors=["pay"],
        mask_only=["pay"],
        categorical=["job", "pay"],
        numeric=["pay", "paid_total", "part", "rest"],
    )
    assert _family(found, "not_asked")  # the mask of the outcome may be read
    assert not _family(found, "conditional_levels")
    assert not [c for c in _family(found, "sum_equals") if "pay" in c["columns"]]
    # the same table with the outcome's values changed gives the same answer
    other = frame.assign(pay=frame["pay"].where(frame["pay"].isna(), 1.0))
    again = _ask(
        other,
        anchors=["pay"],
        mask_only=["pay"],
        categorical=["job", "pay"],
        numeric=["pay", "paid_total", "part", "rest"],
    )
    assert found == again


def test_names_share_a_word_in_any_language():
    assert _name_words("điểm_toán") & _name_words("Điểm Văn") == {"điểm"}
    assert _name_words("minTemp") == {"min", "temp"}
