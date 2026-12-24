"""``same_cells`` compares two columns by meaning: missing values, numbers within a tolerance, text
with edge spaces and Unicode forms, and columns of different types."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from logos_dataset.steps import same_cells

#: Each row holds the written forms of one cell: equal within a row, different between rows.
FORMS_OF_ONE_CELL = [
    [None, np.nan, pd.NA],
    ["", " "],
    ["nan"],
    ["None"],
    [0, -0.0],
    [1, 1.0, 1.0 + 1e-12],
    [2.5, "2.5", " 2.5 "],
    [3, np.int64(3)],
    [np.float32(0.1)],
    [10**20],
    [float("inf")],
    ["abc", " abc"],
    ["Caf\u00e9", "Cafe\u0301"],
    [b"x"],
]


def test_every_pair_of_cells_is_equal_exactly_when_it_is_one_cell_written_twice():
    cells = [(row, form) for row, forms in enumerate(FORMS_OF_ONE_CELL) for form in forms]
    pairs = [(a, b) for a in cells for b in cells]
    left = pd.Series([a for (_, a), _ in pairs], dtype=object)
    right = pd.Series([b for _, (_, b) in pairs], dtype=object)
    expected = [a_row == b_row for (a_row, _), (b_row, _) in pairs]
    wrong = same_cells(left, right) != np.array(expected)
    assert not [pairs[i] for i in np.flatnonzero(wrong)]


@pytest.mark.parametrize(
    ("left", "right", "expected"),
    [
        (
            pd.Series([1.0, np.nan, np.nan, 2.0]),
            pd.Series([1.0 + 1e-12, np.nan, 0.0, 2.5]),
            [True, True, False, False],
        ),
        (
            pd.Series([1, None, 3], dtype="Int64"),
            pd.Series([1.0, None, 4.0], dtype="Float64"),
            [True, True, False],
        ),
        (
            pd.Series([" a", "b ", None, "c"], dtype="string"),
            pd.Series(["a", "b", None, "C"], dtype="string"),
            [True, True, True, False],
        ),
        (pd.Series([1, 2], dtype="Int64"), pd.Series(["1", "x"], dtype="string"), [True, False]),
        (pd.Series([True, False]), pd.Series([1, 0]), [False, False]),
    ],
    ids=["floats", "whole and decimal", "text", "a number and text", "flags and numbers"],
)
def test_columns_of_a_type_are_compared_by_meaning(left, right, expected):
    assert same_cells(left, right).tolist() == expected


def test_empty_columns_and_unequal_lengths():
    empty = pd.Series([], dtype=object)
    assert same_cells(empty, empty).tolist() == []
    with pytest.raises(ValueError):
        same_cells(pd.Series([1, 2]), pd.Series([1]))


def test_a_cell_that_only_lost_its_edge_spaces_is_a_change_of_the_table():
    from logos_dataset.impact import frame_change

    before = pd.DataFrame({"seg": ["west", "WEST ", None], "n": [1, 2, 3]})
    after = pd.DataFrame({"seg": ["west", "WEST", None], "n": [1, 2, 3]})
    assert frame_change(before, after, None)["cells_by_column"] == {"seg": 1}
