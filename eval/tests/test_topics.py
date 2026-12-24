"""The topics' key is counted again from a table: an item code can count agrees or differs, and
one it cannot is left to reading. The tables here are made in the test."""

from __future__ import annotations

import pandas as pd

from logos_eval import topics


def _item(truth, claim="The classes and their balance", **more):
    return {"id": "x", "level": "must_find", "claim": claim, "truth": truth, **more}


FRAME = pd.DataFrame({
    "id": ["1", "2", "3", "4", "5"], "job": ["a", "unknown", "b", "unknown", "a"],
    "y": ["yes", "no", "no", "no", "yes"], "pdays": ["999", "999", "3", "999", "1"],
    "size": ["0.5", "2.5", "10.5", "0.5", "1.5"],
})  # fmt: skip


def test_counts_a_code_the_counts_of_a_column_and_its_values():
    assert topics._count(FRAME, _item({"job": 2}, "'unknown' stands for a missing value")) == (
        "code",
        {"job": 2},
    )
    assert topics._count(FRAME, _item({"yes": 2, "no": 3})) == ("code", {"yes": 2, "no": 3})
    by, found = topics._count(FRAME, _item({"value": 999, "n_rows": 3}, "pdays 999 is a code"))
    assert found == {"value": 999, "n_rows": 3}
    assert topics._count(FRAME, _item({"values": [1, 3, 999]}, "pdays takes few values"))[1] == {
        "values": [1, 3, 999]
    }


def test_feature_ranges_leave_out_a_column_that_names_the_row():
    by, found = topics._count(FRAME, _item({"largest_range": 998.0, "smallest_range": 10.0},
                                           "Feature ranges differ widely"))  # fmt: skip
    assert found == {"largest_range": 998.0, "smallest_range": 10.0}  # not the id's 4


def test_a_key_that_differs_from_its_table_is_not_the_same():
    _, found = topics._count(FRAME, _item({"yes": 3, "no": 2}))
    assert not topics._same(found, {"yes": 3, "no": 2}, None)
    assert topics._same({"r": 2645.3}, {"r": 2645.28}, "1%")
    assert not topics._same({"r": 2700.0}, {"r": 2645.28}, "1%")


def test_a_behaviour_is_judged_by_reading():
    by, why = topics._count(FRAME, _item({}, "Recommending duration as a predictor"))
    assert by == "by_reading" and "behaviour" in why
