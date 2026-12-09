"""The p values of a cell are found under the names a model gives them, each test once."""

import pytest

from management.workspace.explore.claims import correction


def _cell(columns, rows):
    return {"result": {"columns": columns, "rows": rows}}


def test_a_p_value_prefixed_with_its_test_and_written_on_every_group_is_one_test():
    cell = _cell(
        ["sms_reminder", "no_show_rate", "n", "chi_square_p_value"],
        [
            {"sms_reminder": 0, "no_show_rate": 0.31, "n": 3051, "chi_square_p_value": 0.01},
            {"sms_reminder": 1, "no_show_rate": 0.20, "n": 3677, "chi_square_p_value": 0.01},
        ],
    )
    found = correction(cell, 2)
    assert found["column"] == "chi_square_p_value" and found["p_values"] == [0.01]
    assert found["m"] == 2 and found["adjusted"] == pytest.approx([0.02])


def test_a_result_without_p_values_stays_uncorrected():
    cell = _cell(["district", "top_p"], [{"district": "North", "top_p": 0.4}])
    assert correction(cell, 3) == {"method": None, "m": 3, "label": "uncorrected"}
