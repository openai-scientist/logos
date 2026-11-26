"""S3 at its one rule: a released count of rows, or a statistic on fewer than min_cell rows, is
refused, and the refusal names where, the column and the level."""

import json

import pytest

from logos_contract.disclosure import disclosure_problem, small_cells, small_level

MIN_CELL = 5
ESTIMATE = {"value": 0.4, "ci_low": 0.1, "ci_high": 0.7, "p_value": 0.01}
CSV_SMALL = b"level,count\nyes,3\nno,120\n"
MARKDOWN_SMALL = b"| level | count |\n| --- | --- |\n| yes | 3 |\n| no | 120 |\n"


@pytest.mark.parametrize(
    ("body", "paths", "column", "level"),
    [
        ({"group": {"count": 3}}, ["group.count"], None, None),
        ({"estimate": {**ESTIMATE, "n_used": 3}}, ["estimate.n_used"], None, None),
        ({"estimate": {**ESTIMATE, "n_used": 400}}, [], None, None),  # positive control
        (
            {"column": "pregnancies", "counts": {"17": 3, "2": 140}},
            ["counts.17"],
            "pregnancies",
            "17",
        ),
        ({"cells": [[3, 40], [38, 52]]}, ["cells[0][0]"], None, None),
        ({"permutations": 3, "null": {"bins": [{"permutations": 2}]}}, [], None, None),
    ],
    ids=["count", "n_used", "estimate_over_400", "frequency_table", "cell_table", "own_tally"],
)
def test_the_rule_decides_by_what_a_value_is(body, paths, column, level):
    found = small_cells(body, MIN_CELL)
    assert [(f.path, f.column, f.level) for f in found] == [(p, column, level) for p in paths]


@pytest.mark.parametrize(
    ("data", "media_type", "refused"),
    [
        (json.dumps({"count": 3}).encode(), "application/json", True),
        (CSV_SMALL, "text/csv", True),
        (MARKDOWN_SMALL, "text/markdown", True),
        (b"level,count\nyes,30\nno,120\n", "text/csv", False),  # positive control
        (b"a small group of 3 rows", "text/plain", False),
    ],
    ids=["json", "csv", "markdown", "csv_over_floor", "free_text"],
)
def test_every_render_of_a_table_is_held_to_the_same_rule(data, media_type, refused):
    assert (disclosure_problem(data, media_type, MIN_CELL) is not None) is refused


def test_a_categorical_level_under_the_floor_is_named_and_a_measurement_has_no_levels():
    found = small_level("pregnancies", {"0": 120, "17": 3}, MIN_CELL)
    assert (found.column, found.level, found.rule) == ("pregnancies", "17", "small_level")
    many = {str(i): 3 for i in range(30)}
    assert small_level("glucose", many, MIN_CELL, numeric=True) is None  # a measured exposure
    assert small_level("glucose", many, MIN_CELL, numeric=False) is not None
