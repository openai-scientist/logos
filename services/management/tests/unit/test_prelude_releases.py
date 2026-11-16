"""Prelude releases have fixed fields and registered positional column names."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from management.runners.releases import _valid_result, released_table


@pytest.fixture
def core():
    return json.loads(
        (Path(__file__).parents[1] / "fakes" / "prelude_core_receipt.json").read_text()
    )


def test_prelude_answers_rebuild_quality_keys_and_hash_in_call_order(core):
    assert _valid_result(2, core, 2)
    table = released_table(
        {"version": 2, "result": core}, SimpleNamespace(column_names=["shared", ""])
    )
    quality = table[0]["quality"]
    assert quality["duplicate_rows"] is None
    assert quality["columns"]["shared"]["completeness"] == {
        "value": None,
        "reason": "near_complete",
    }
    assert quality["columns"]["v2"]["uniqueness"] == {"value": None, "reason": "pending"}
    assert quality["columns"]["v2"]["validity"] == {"value": None, "reason": "no check yet"}
    assert quality["timeliness"] == {"value": None, "reason": "not shown at this disclosure level"}
    assert quality["unit_candidates"] == [{"column": "shared", "n_units": 100, "n_rows": 120}]
    assert table[1] == {
        "keys": {"shared": {"unique": False, "missing": None, "row_sequence": False}}
    }
    assert table[2] == {"hash": "a" * 64, "rows": 120}


@pytest.mark.parametrize(
    "index,field,value",
    [
        (0, "extra", "canary"),
        (0, "rows", 119),
        (0, "rows", True),
        (0, "duplicate_rows", 3),
        (0, "duplicate_rows", 130),
        (1, "keys", [{"p": 2, "unique": True, "missing": 0, "row_sequence": False}]),
        (1, "keys", [{"p": 0, "unique": 1, "missing": 0, "row_sequence": False}]),
        (1, "keys", [{"p": 0, "unique": True, "missing": 2, "row_sequence": False}]),
        (2, "hash", "canary"),
        (2, "rows", 119),
        (2, "extra", "canary"),
    ],
)
def test_bad_answer_keys_counts_positions_and_hashes_are_rejected(core, index, field, value):
    core["answers"][index][field] = value
    assert not _valid_result(2, core, 2)


@pytest.mark.parametrize(
    "change",
    [
        {"p": 2},
        {"p": True},
        {"label": "canary"},
        {"completeness": 1.1},
        {"completeness": True},
        {"completeness_reason": "canary"},
        {"uniqueness_reason": "canary"},
        {"completeness": 0.9, "completeness_reason": "near_complete"},
        {"uniqueness": float("nan"), "uniqueness_reason": None},
    ],
)
def test_bad_column_positions_shares_and_reasons_are_rejected(core, change):
    core["answers"][0]["columns"][0].update(change)
    assert not _valid_result(2, core, 2)


def test_duplicate_column_positions_are_rejected(core):
    core["answers"][0]["columns"][1]["p"] = 0
    assert not _valid_result(2, core, 2)


def test_released_numeric_shares_remain_values_and_follow_call_order(core):
    column = core["answers"][0]["columns"][0]
    column.update(completeness=1, completeness_reason=None, uniqueness=0.75, uniqueness_reason=None)
    core["answers"].reverse()
    assert _valid_result(2, core, 2)
    answers = released_table(
        {"version": 2, "result": core}, SimpleNamespace(column_names=["shared", "v2"])
    )
    assert answers[0] == {"hash": "a" * 64, "rows": 120}
    dimensions = answers[2]["quality"]["columns"]["shared"]
    assert dimensions["completeness"] == {"value": 1}
    assert dimensions["uniqueness"] == {"value": 0.75}


@pytest.mark.parametrize(
    "field,value",
    [
        ("columns", []),
        ("columns", [{"p": 0}]),
        ("columns", "canary"),
        ("unit_candidates", [{"p": 0, "n_units": 3, "n_rows": 120}]),
        ("unit_candidates", [{"p": 2, "n_units": 100, "n_rows": 120}]),
        ("unit_candidates", [{"p": 0, "n_units": 130, "n_rows": 120}]),
        ("unit_candidates", [{"p": 0, "n_units": 100, "n_rows": 120, "label": "canary"}]),
    ],
)
def test_malformed_quality_columns_and_unit_candidates_are_rejected(core, field, value):
    core["answers"][0][field] = value
    assert not _valid_result(2, core, 2)
