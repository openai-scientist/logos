"""``same_cells`` compares two columns by meaning: missing values, numbers within a tolerance, text
with edge spaces and Unicode forms, and columns of different types."""

from __future__ import annotations

import numpy as np
import pandas as pd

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
